use crate::i18n::Localizer;

/// Distinct stages displayed by the client loading screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadingPhase {
    /// Generating spawn-area voxel chunks.
    GenerateWorld,
    /// Starting an embedded QUIC host server.
    OpenHost,
    /// Connecting to a remote server.
    ConnectServer,
    /// Receiving initial world state from a remote server.
    SyncWorld,
}

/// Progress and animation state for [`LoadingPhase`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadingState {
    phase: LoadingPhase,
    frame: u8,
    completed_steps: usize,
    total_steps: usize,
}

impl LoadingState {
    /// Creates a 1-step loading tracker for `phase`.
    #[must_use]
    pub fn new(phase: LoadingPhase) -> Self {
        Self::with_total(phase, 1)
    }

    /// Creates a loading tracker expecting `total_steps > 0`.
    ///
    /// # Panics
    ///
    /// Panics if `total_steps == 0`.
    #[must_use]
    pub fn with_total(phase: LoadingPhase, total_steps: usize) -> Self {
        assert!(
            total_steps > 0,
            "loading total_steps must be greater than zero"
        );
        Self {
            phase,
            frame: 0,
            completed_steps: 0,
            total_steps,
        }
    }

    /// Advances the discrete animation step.
    pub const fn advance(&mut self) {
        self.frame = (self.frame + 1) % 4;
    }

    /// Updates completed step progress (`<= total_steps`).
    ///
    /// # Panics
    ///
    /// Panics if `completed_steps > self.total_steps`.
    pub fn set_completed_steps(&mut self, completed_steps: usize) {
        assert!(
            completed_steps <= self.total_steps,
            "loading completed_steps exceeded total_steps"
        );
        self.completed_steps = completed_steps;
    }

    /// Returns completed steps so far.
    #[must_use]
    pub const fn completed_steps(&self) -> usize {
        self.completed_steps
    }

    /// Returns total steps for this loading phase.
    #[must_use]
    pub const fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Returns normalized progress in `0.0..=1.0`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn progress_fraction(&self) -> f32 {
        self.completed_steps as f32 / self.total_steps as f32
    }

    /// Returns `true` when all steps have finished.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.completed_steps == self.total_steps
    }

    /// Discrete spinner character retained for headless view-model checks.
    #[must_use]
    pub fn spinner(&self) -> char {
        ['|', '/', '-', '\\'][usize::from(self.frame)]
    }

    /// Continuous phase angle in `[0, 2π)` for the compute-rendered loading ring.
    #[must_use]
    pub fn pulse_phase(&self) -> f32 {
        (f32::from(self.frame) / 4.0) * std::f32::consts::TAU
    }

    /// Returns the active [`LoadingPhase`].
    #[must_use]
    pub const fn phase(&self) -> LoadingPhase {
        self.phase
    }

    /// Returns the localization key for the active [`LoadingPhase`].
    #[must_use]
    pub const fn label_key(&self) -> &'static str {
        match self.phase {
            LoadingPhase::GenerateWorld => "loading.generate_world",
            LoadingPhase::OpenHost => "loading.open_host",
            LoadingPhase::ConnectServer => "loading.connect_server",
            LoadingPhase::SyncWorld => "loading.sync_world",
        }
    }

    /// Resolves the localized loading phase label via `localizer`.
    #[must_use]
    pub fn localized_label<'a>(&self, localizer: &'a Localizer) -> &'a str {
        localizer.get(self.label_key())
    }

    /// Selects from pre-resolved loading phase strings.
    #[must_use]
    pub const fn label<'a>(
        &self,
        generate_world_text: &'a str,
        open_host_text: &'a str,
        connect_server_text: &'a str,
        sync_world_text: &'a str,
    ) -> &'a str {
        match self.phase {
            LoadingPhase::GenerateWorld => generate_world_text,
            LoadingPhase::OpenHost => open_host_text,
            LoadingPhase::ConnectServer => connect_server_text,
            LoadingPhase::SyncWorld => sync_world_text,
        }
    }
}
