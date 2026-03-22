#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadingPhase {
    GenerateWorld,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadingState {
    phase: LoadingPhase,
    frame: u8,
}

impl LoadingState {
    #[must_use]
    pub fn new(phase: LoadingPhase) -> Self {
        Self { phase, frame: 0 }
    }

    pub fn advance(&mut self) {
        self.frame = (self.frame + 1) % 4;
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
    pub fn label<'a>(&self, loading_text: &'a str) -> &'a str {
        match self.phase {
            LoadingPhase::GenerateWorld => loading_text,
        }
    }
}
