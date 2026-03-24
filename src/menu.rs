use crate::game_mode::GameMode;
use crate::i18n::MenuStrings;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartMenuAction {
    NewGame,
    Continue,
    Settings,
    Exit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartMenuState {
    selected_action: usize,
    selected_mode: GameMode,
    continue_available: bool,
}

impl Default for StartMenuState {
    fn default() -> Self {
        Self {
            selected_action: 0,
            selected_mode: GameMode::default(),
            continue_available: false,
        }
    }
}

impl StartMenuAction {
    #[must_use]
    pub fn label(self, strings: &MenuStrings) -> &str {
        match self {
            Self::NewGame => &strings.new_game,
            Self::Continue => &strings.continue_game,
            Self::Settings => &strings.settings,
            Self::Exit => &strings.exit,
        }
    }
}

impl StartMenuState {
    pub const ITEMS: [StartMenuAction; 4] = [
        StartMenuAction::NewGame,
        StartMenuAction::Continue,
        StartMenuAction::Settings,
        StartMenuAction::Exit,
    ];

    #[must_use]
    pub fn selected(&self) -> StartMenuAction {
        Self::ITEMS[self.selected_action]
    }

    #[must_use]
    pub fn selected_mode(&self) -> GameMode {
        self.selected_mode
    }

    #[must_use]
    pub fn continue_available(&self) -> bool {
        self.continue_available
    }

    pub fn select(&mut self, action: StartMenuAction) {
        self.selected_action = Self::ITEMS
            .iter()
            .position(|candidate| *candidate == action)
            .expect("selected start menu action must exist in menu items");
    }

    pub fn select_mode(&mut self, mode: GameMode) {
        self.selected_mode = mode;
    }

    pub fn set_continue_available(&mut self, continue_available: bool) {
        self.continue_available = continue_available;
    }

    pub fn move_next(&mut self) {
        self.selected_action = (self.selected_action + 1) % Self::ITEMS.len();
    }

    pub fn move_prev(&mut self) {
        self.selected_action = if self.selected_action == 0 {
            Self::ITEMS.len() - 1
        } else {
            self.selected_action - 1
        };
    }

    pub fn cycle_mode_next(&mut self) {
        self.selected_mode = self.selected_mode.next();
    }

    pub fn cycle_mode_prev(&mut self) {
        self.selected_mode = self.selected_mode.previous();
    }

    #[must_use]
    pub fn is_enabled(&self, action: StartMenuAction) -> bool {
        match action {
            StartMenuAction::Continue => self.continue_available,
            StartMenuAction::NewGame | StartMenuAction::Settings | StartMenuAction::Exit => true,
        }
    }
}
