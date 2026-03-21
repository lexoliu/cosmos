#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartMenuAction {
    SinglePlayer,
    MultiPlayer,
    Settings,
    Quit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartMenuState {
    selected: usize,
}

impl Default for StartMenuState {
    fn default() -> Self {
        Self { selected: 0 }
    }
}

impl StartMenuState {
    pub const ITEMS: [StartMenuAction; 4] = [
        StartMenuAction::SinglePlayer,
        StartMenuAction::MultiPlayer,
        StartMenuAction::Settings,
        StartMenuAction::Quit,
    ];

    #[must_use]
    pub fn selected(&self) -> StartMenuAction {
        Self::ITEMS[self.selected]
    }

    pub fn move_next(&mut self) {
        self.selected = (self.selected + 1) % Self::ITEMS.len();
    }

    pub fn move_prev(&mut self) {
        self.selected = if self.selected == 0 {
            Self::ITEMS.len() - 1
        } else {
            self.selected - 1
        };
    }
}
