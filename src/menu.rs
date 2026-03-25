use crate::game_mode::GameMode;
use crate::i18n::MenuStrings;
use crate::save::SaveSlotSummary;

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
    save_browser_open: bool,
    selected_save: Option<usize>,
    rename_buffer: String,
    save_slots: Vec<SaveSlotSummary>,
}

impl Default for StartMenuState {
    fn default() -> Self {
        Self {
            selected_action: 0,
            selected_mode: GameMode::default(),
            save_browser_open: false,
            selected_save: None,
            rename_buffer: String::new(),
            save_slots: Vec::new(),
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
        !self.save_slots.is_empty()
    }

    pub fn select(&mut self, action: StartMenuAction) {
        self.selected_action = Self::ITEMS
            .iter()
            .position(|candidate| *candidate == action)
            .expect("selected start menu action must exist in menu items");
        if action != StartMenuAction::Continue {
            self.close_save_browser();
        }
    }

    pub fn select_mode(&mut self, mode: GameMode) {
        self.selected_mode = mode;
    }

    pub fn replace_saves(&mut self, save_slots: Vec<SaveSlotSummary>) {
        self.save_slots = save_slots;
        if self.save_slots.is_empty() {
            self.save_browser_open = false;
            self.selected_save = None;
            self.rename_buffer.clear();
            return;
        }
        let selected = self
            .selected_save
            .unwrap_or(0)
            .min(self.save_slots.len() - 1);
        self.selected_save = Some(selected);
        self.rename_buffer = self.save_slots[selected].meta.name.clone();
    }

    #[must_use]
    pub fn save_browser_open(&self) -> bool {
        self.save_browser_open
    }

    pub fn open_save_browser(&mut self) {
        assert!(
            self.continue_available(),
            "cannot open save browser without saves"
        );
        self.save_browser_open = true;
        if self.selected_save.is_none() {
            self.select_save(0);
        }
    }

    pub fn close_save_browser(&mut self) {
        self.save_browser_open = false;
    }

    #[must_use]
    pub fn save_slots(&self) -> &[SaveSlotSummary] {
        &self.save_slots
    }

    #[must_use]
    pub fn selected_save_index(&self) -> Option<usize> {
        self.selected_save
    }

    #[must_use]
    pub fn selected_save(&self) -> Option<&SaveSlotSummary> {
        self.selected_save.map(|index| &self.save_slots[index])
    }

    pub fn select_save(&mut self, index: usize) {
        assert!(
            index < self.save_slots.len(),
            "save slot index out of range"
        );
        self.selected_save = Some(index);
        self.rename_buffer = self.save_slots[index].meta.name.clone();
    }

    #[must_use]
    pub fn rename_buffer(&self) -> &str {
        &self.rename_buffer
    }

    #[must_use]
    pub fn rename_buffer_mut(&mut self) -> &mut String {
        &mut self.rename_buffer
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
            StartMenuAction::Continue => self.continue_available(),
            StartMenuAction::NewGame | StartMenuAction::Settings | StartMenuAction::Exit => true,
        }
    }
}
