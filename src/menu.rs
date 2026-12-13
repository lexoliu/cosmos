use crate::game_mode::GameMode;
use crate::i18n::Localizer;
use crate::save::SaveSlotSummary;

/// Default UDP/QUIC port used when hosting a game.
pub const DEFAULT_HOST_PORT: u16 = 44777;

/// Top-level actions available from the start menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartMenuAction {
    /// Create a fresh singleplayer world.
    NewGame,
    /// Open the singleplayer save browser and resume a saved world.
    Continue,
    /// Host a multiplayer session.
    HostGame,
    /// Connect to a remote server.
    JoinServer,
    /// Open settings.
    Settings,
    /// Exit the application.
    Exit,
}

/// Interactive state for the start menu screen.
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
    invitation_code_buffer: String,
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
            invitation_code_buffer: String::new(),
            network_error: None,
        }
    }
}

impl StartMenuAction {
    /// Returns the localized label for this menu button.
    #[must_use]
    pub fn label(self, localizer: &Localizer) -> &str {
        localizer.get(self.i18n_key())
    }

    /// Returns the localization key for this menu button.
    #[must_use]
    pub const fn i18n_key(self) -> &'static str {
        match self {
            Self::NewGame => "menu.new_game",
            Self::Continue => "menu.continue_game",
            Self::HostGame => "menu.host_game",
            Self::JoinServer => "menu.join_server",
            Self::Settings => "menu.settings",
            Self::Exit => "menu.exit",
        }
    }
}

impl StartMenuState {
    /// Ordered start menu actions.
    pub const ITEMS: [StartMenuAction; 6] = [
        StartMenuAction::NewGame,
        StartMenuAction::Continue,
        StartMenuAction::HostGame,
        StartMenuAction::JoinServer,
        StartMenuAction::Settings,
        StartMenuAction::Exit,
    ];

    /// Currently highlighted menu action.
    #[must_use]
    pub const fn selected(&self) -> StartMenuAction {
        Self::ITEMS[self.selected_action]
    }

    /// Selected game mode for new worlds.
    #[must_use]
    pub const fn selected_mode(&self) -> GameMode {
        self.selected_mode
    }

    /// Whether at least one singleplayer save exists.
    #[must_use]
    pub const fn continue_available(&self) -> bool {
        !self.save_slots.is_empty()
    }

    /// Selects a menu action and closes the save browser when switching away from Continue.
    ///
    /// # Panics
    ///
    /// Panics if `action` is not present in [`Self::ITEMS`].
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

    /// Sets the selected game mode.
    pub const fn select_mode(&mut self, mode: GameMode) {
        self.selected_mode = mode;
    }

    /// Replaces the listed singleplayer save slots.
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

    /// Whether the Continue save browser panel is open.
    #[must_use]
    pub const fn save_browser_open(&self) -> bool {
        self.save_browser_open
    }

    /// Opens the Continue save browser panel.
    pub fn open_save_browser(&mut self) {
        self.save_browser_open = true;
        if self.selected_save.is_none() && !self.save_slots.is_empty() {
            self.select_save(0);
        }
    }

    /// Closes the Continue save browser panel.
    pub const fn close_save_browser(&mut self) {
        self.save_browser_open = false;
    }

    /// Returns the discovered save slot summaries.
    #[must_use]
    pub fn save_slots(&self) -> &[SaveSlotSummary] {
        &self.save_slots
    }

    /// Returns the highlighted save slot index, if any.
    #[must_use]
    pub const fn selected_save_index(&self) -> Option<usize> {
        self.selected_save
    }

    /// Returns the highlighted save slot summary, if any.
    #[must_use]
    pub fn selected_save(&self) -> Option<&SaveSlotSummary> {
        self.selected_save.map(|index| &self.save_slots[index])
    }

    /// Selects a save slot by index.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.save_slots().len()`.
    pub fn select_save(&mut self, index: usize) {
        assert!(
            index < self.save_slots.len(),
            "save slot index out of range"
        );
        self.selected_save = Some(index);
        self.rename_buffer = self.save_slots[index].meta.name.clone();
    }

    /// Current save rename text buffer.
    #[must_use]
    pub fn rename_buffer(&self) -> &str {
        &self.rename_buffer
    }

    /// Mutable access to the save rename text buffer.
    #[must_use]
    pub const fn rename_buffer_mut(&mut self) -> &mut String {
        &mut self.rename_buffer
    }

    /// Current player display name buffer.
    #[must_use]
    pub fn player_name_buffer(&self) -> &str {
        &self.player_name_buffer
    }

    /// Mutable access to the player display name buffer.
    #[must_use]
    pub const fn player_name_buffer_mut(&mut self) -> &mut String {
        &mut self.player_name_buffer
    }

    /// Current host UDP/QUIC port input buffer.
    #[must_use]
    pub fn host_port_buffer(&self) -> &str {
        &self.host_port_buffer
    }

    /// Mutable access to the host port buffer.
    #[must_use]
    pub const fn host_port_buffer_mut(&mut self) -> &mut String {
        &mut self.host_port_buffer
    }

    /// Current remote server socket address buffer.
    #[must_use]
    pub fn server_addr_buffer(&self) -> &str {
        &self.server_addr_buffer
    }

    /// Mutable access to the remote server address buffer.
    #[must_use]
    pub const fn server_addr_buffer_mut(&mut self) -> &mut String {
        &mut self.server_addr_buffer
    }

    /// Optional invitation code entered on the Join Server form.
    #[must_use]
    pub fn invitation_code_buffer(&self) -> &str {
        &self.invitation_code_buffer
    }

    /// Mutable access to the Join Server invitation code input buffer.
    #[must_use]
    pub const fn invitation_code_buffer_mut(&mut self) -> &mut String {
        &mut self.invitation_code_buffer
    }

    /// Returns a normalized optional invitation code (`None` when blank).
    #[must_use]
    pub fn normalized_invitation_code(&self) -> Option<String> {
        let trimmed = self.invitation_code_buffer.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    }

    /// Populates the default player name when empty.
    ///
    /// # Panics
    ///
    /// Panics if `name` is blank after trimming.
    pub fn set_default_player_name(&mut self, name: String) {
        assert!(
            !name.trim().is_empty(),
            "default player name must not be blank"
        );
        if self.player_name_buffer.trim().is_empty() {
            self.player_name_buffer = name;
        }
    }

    /// Current network error banner, if any.
    #[must_use]
    pub fn network_error(&self) -> Option<&str> {
        self.network_error.as_deref()
    }

    /// Records a network error message for display on the start menu.
    ///
    /// # Panics
    ///
    /// Panics if `message` is blank after trimming.
    pub fn set_network_error(&mut self, message: String) {
        assert!(
            !message.trim().is_empty(),
            "network error message must not be blank"
        );
        self.network_error = Some(message);
    }

    /// Clears any network error banner.
    pub fn clear_network_error(&mut self) {
        self.network_error = None;
    }

    /// Moves menu selection forward.
    pub const fn move_next(&mut self) {
        self.selected_action = (self.selected_action + 1) % Self::ITEMS.len();
    }

    /// Moves menu selection backward.
    pub const fn move_prev(&mut self) {
        self.selected_action = if self.selected_action == 0 {
            Self::ITEMS.len() - 1
        } else {
            self.selected_action - 1
        };
    }

    /// Cycles game mode forward.
    pub const fn cycle_mode_next(&mut self) {
        self.selected_mode = self.selected_mode.next();
    }

    /// Cycles game mode backward.
    pub const fn cycle_mode_prev(&mut self) {
        self.selected_mode = self.selected_mode.previous();
    }

    /// Returns whether `action` is enabled.
    #[must_use]
    #[allow(clippy::unused_self)]
    pub const fn is_enabled(&self, _action: StartMenuAction) -> bool {
        true
    }
}
