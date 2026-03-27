#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadingPhase {
    GenerateWorld,
    OpenHost,
    ConnectServer,
    SyncWorld,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadingState {
    phase: LoadingPhase,
    frame: u8,
    completed_steps: usize,
    total_steps: usize,
}

impl LoadingState {
    #[must_use]
    pub fn new(phase: LoadingPhase) -> Self {
        Self::with_total(phase, 1)
    }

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

    pub fn advance(&mut self) {
        self.frame = (self.frame + 1) % 4;
    }

    pub fn set_completed_steps(&mut self, completed_steps: usize) {
        assert!(
            completed_steps <= self.total_steps,
            "loading completed_steps exceeded total_steps"
        );
        self.completed_steps = completed_steps;
    }

    #[must_use]
    pub fn completed_steps(&self) -> usize {
        self.completed_steps
    }

    #[must_use]
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    #[must_use]
    pub fn progress_fraction(&self) -> f32 {
        self.completed_steps as f32 / self.total_steps as f32
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.completed_steps == self.total_steps
    }

    #[must_use]
    pub fn spinner(&self) -> char {
        ['|', '/', '-', '\\'][usize::from(self.frame)]
    }

    #[must_use]
    pub fn phase(&self) -> LoadingPhase {
        self.phase
    }

    #[must_use]
    pub fn label<'a>(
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
