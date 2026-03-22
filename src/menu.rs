use crate::i18n::MenuStrings;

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

impl StartMenuAction {
    #[must_use]
    pub fn label(self, strings: &MenuStrings) -> &str {
        match self {
            Self::SinglePlayer => &strings.single_player,
            Self::MultiPlayer => &strings.multi_player,
            Self::Settings => &strings.settings,
            Self::Quit => &strings.quit,
        }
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

    pub fn select(&mut self, action: StartMenuAction) {
        self.selected = Self::ITEMS
            .iter()
            .position(|candidate| *candidate == action)
            .expect("selected start menu action must exist in menu items");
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
