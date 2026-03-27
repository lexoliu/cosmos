use crate::game_mode::GameMode;
use crate::i18n::MenuStrings;
use crate::save::SaveSlotSummary;

pub const DEFAULT_HOST_PORT: u16 = 44777;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartMenuAction {
    NewGame,
    Continue,
    HostGame,
    JoinServer,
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
    player_name_buffer: String,
    host_port_buffer: String,
    server_addr_buffer: String,
    network_error: Option<String>,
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
            player_name_buffer: String::new(),
            host_port_buffer: DEFAULT_HOST_PORT.to_string(),
            server_addr_buffer: format!("127.0.0.1:{DEFAULT_HOST_PORT}"),
            network_error: None,
        }
    }
}

impl StartMenuAction {
    #[must_use]
    pub fn label(self, strings: &MenuStrings) -> &str {
        match self {
            Self::NewGame => &strings.new_game,
            Self::Continue => &strings.continue_game,
            Self::HostGame => &strings.host_game,
            Self::JoinServer => &strings.join_server,
            Self::Settings => &strings.settings,
            Self::Exit => &strings.exit,
        }
    }
}

impl StartMenuState {
    pub const ITEMS: [StartMenuAction; 6] = [
        StartMenuAction::NewGame,
        StartMenuAction::Continue,
        StartMenuAction::HostGame,
        StartMenuAction::JoinServer,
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
        self.network_error = None;
    }

    pub fn select_mode(&mut self, mode: GameMode) {
        self.selected_mode = mode;
    }

    pub fn replace_saves(&mut self, save_slots: Vec<SaveSlotSummary>) {
        self.save_slots = save_slots;
        if self.save_slots.is_empty() {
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
        self.save_browser_open = true;
        if self.selected_save.is_none() && !self.save_slots.is_empty() {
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

    #[must_use]
    pub fn player_name_buffer(&self) -> &str {
        &self.player_name_buffer
    }

    #[must_use]
    pub fn player_name_buffer_mut(&mut self) -> &mut String {
        &mut self.player_name_buffer
    }

    #[must_use]
    pub fn host_port_buffer(&self) -> &str {
        &self.host_port_buffer
    }

    #[must_use]
    pub fn host_port_buffer_mut(&mut self) -> &mut String {
        &mut self.host_port_buffer
    }

    #[must_use]
    pub fn server_addr_buffer(&self) -> &str {
        &self.server_addr_buffer
    }

    #[must_use]
    pub fn server_addr_buffer_mut(&mut self) -> &mut String {
        &mut self.server_addr_buffer
    }

    pub fn set_default_player_name(&mut self, name: String) {
        assert!(
            !name.trim().is_empty(),
            "default player name must not be blank"
        );
        if self.player_name_buffer.trim().is_empty() {
            self.player_name_buffer = name;
        }
    }

    #[must_use]
    pub fn network_error(&self) -> Option<&str> {
        self.network_error.as_deref()
    }

    pub fn set_network_error(&mut self, message: String) {
        assert!(
            !message.trim().is_empty(),
            "network error message must not be blank"
        );
        self.network_error = Some(message);
    }

    pub fn clear_network_error(&mut self) {
        self.network_error = None;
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
            StartMenuAction::Continue => true,
            StartMenuAction::NewGame
            | StartMenuAction::HostGame
            | StartMenuAction::JoinServer
            | StartMenuAction::Settings
            | StartMenuAction::Exit => true,
        }
    }
}
