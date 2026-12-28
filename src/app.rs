use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use cosmos_compiled_assets as compiled_assets;
use cosmos_core::achievement::AchievementRegistry;
use cosmos_core::behavior::BehaviorTreeRegistry;
use cosmos_core::biome::BiomeRegistry;
use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_core::creature::CreatureRegistry;
use cosmos_core::identity::DisplayName;
use cosmos_core::item::ItemRegistry;
use cosmos_core::material::MaterialRegistry;
use cosmos_core::poi::PoiRegistry;
use cosmos_core::recipe::RecipeRegistry;
use cosmos_engine::ServerModeKind;
use cosmos_industry::MachineRegistry;
use cosmos_planet::{
    GameWorld, PlanetDef, PlanetRegistry, SpawnArea, VegetationRegistry, generate_chunk,
};

use cosmos_storage::{ChunkRecord, decode_chunk_bundle};
use cosmos_voxel::ChunkData;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::game_mode::GameMode;
use crate::i18n::Localizer;
use crate::identity::{
    FriendList, LocalIdentity, default_friends_path, default_identity_path, format_short_code,
    parse_short_code,
};
use crate::ingame::InGameSession;
use crate::loading::{LoadingPhase, LoadingState};
use crate::menu::{DEFAULT_HOST_PORT, StartMenuAction, StartMenuState};
use crate::network_session::{
    HostSessionLaunch, JoinSessionLaunch, RemoteSessionLaunch, subscribe_region_from_center,
};
use crate::save::{self, ResumeSnapshot};
use crate::settings::{
    AppSettings, BindingAction, GamepadBindingAction, GamepadButtonBinding, InputBinding,
    SettingsCategory, SettingsScreenState, default_settings_path,
};

#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum AppScreen {
    StartMenu(StartMenuState),
    Loading(LoadingSession),
    RemoteLoading(RemoteLoadingState),
    InGame(InGameSession),
    Settings(SettingsScreenState),
    Exiting,
}

impl AppScreen {
    /// The renderer can prepare the initial view before gameplay takes input.
    pub fn scene_mut(&mut self) -> Option<&mut InGameSession> {
        match self {
            Self::InGame(session) => Some(session),
            Self::Loading(LoadingSession::View { session, .. }) => Some(session),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum LoadingSession {
    Terrain(Box<SpawnLoader>),
    View {
        state: LoadingState,
        session: Box<InGameSession>,
        view: InitialView,
    },
}

#[derive(Debug, Default)]
pub struct InitialView {
    samples: u64,
    fewest_pixels: u64,
    lowest_sampling: f32,
    completion: Option<flume::Receiver<()>>,
}

impl InitialView {
    fn submitted(
        &mut self,
        render: (u32, u32),
        output: (u32, u32),
        sampling: f32,
    ) -> Option<impl FnOnce() + Send + 'static + use<>> {
        let pixels = u64::from(render.0) * u64::from(render.1);
        // Expensive frames can fill the reconstruction history before
        // their timings arrive. Count coverage from each new low only,
        // so recovery or oscillation cannot keep the player in loading.
        if self.samples == 0 || pixels < self.fewest_pixels || sampling < self.lowest_sampling {
            self.samples = 0;
            self.fewest_pixels = pixels;
            self.lowest_sampling = sampling;
            self.completion = None;
        }
        if self.completion.is_some() {
            return None;
        }
        // Both temporal histories need a frame. Below native resolution,
        // accumulate at least one input sample per output pixel on average.
        let reprojected = self.samples != 0;
        self.samples += pixels;
        if !reprojected || self.samples < u64::from(output.0) * u64::from(output.1) {
            return None;
        }
        let (tx, rx) = flume::bounded(1);
        self.completion = Some(rx);
        Some(move || {
            // A cheaper view, resize or cancelled load drops the old receiver.
            let _ = tx.try_send(());
        })
    }
}

#[derive(Debug)]
pub struct SpawnLoader {
    state: LoadingState,
    pub(crate) world: GameWorld,
    source: Arc<SpawnTerrain>,
    game_mode: GameMode,
    remaining_chunks: VecDeque<ChunkCoord>,
    pending: VecDeque<flume::Receiver<anyhow::Result<ChunkData>>>,
    resume: Option<ResumeSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteLoadingState {
    state: LoadingState,
    launch: RemoteSessionLaunch,
}

impl RemoteLoadingState {
    #[must_use]
    pub fn new(launch: RemoteSessionLaunch, phase: LoadingPhase) -> Self {
        Self {
            state: LoadingState::with_total(phase, 1),
            launch,
        }
    }

    #[must_use]
    pub const fn state(&self) -> &LoadingState {
        &self.state
    }

    #[must_use]
    pub const fn launch(&self) -> &RemoteSessionLaunch {
        &self.launch
    }

    pub fn set_phase(&mut self, phase: LoadingPhase) {
        self.state = LoadingState::with_total(phase, 1);
    }
}

// Workers read only the generation inputs and saved records. The game
// thread owns the world and installs chunks in request order.
#[derive(Debug)]
struct SpawnTerrain {
    planet: PlanetDef,
    biomes: BiomeRegistry,
    vegetation: VegetationRegistry,
    pois: PoiRegistry,
    saved: FxHashMap<ChunkCoord, ChunkRecord>,
}

impl SpawnTerrain {
    fn load(&self, coord: ChunkCoord) -> anyhow::Result<ChunkData> {
        if let Some(record) = self.saved.get(&coord) {
            use anyhow::Context;
            return Ok(decode_chunk_bundle(record)
                .with_context(|| format!("decode saved terrain at {coord:?}"))?
                .chunk);
        }
        Ok(generate_chunk(
            &self.planet,
            &self.biomes,
            &self.vegetation,
            &self.pois,
            coord,
        ))
    }
}

impl LoadingSession {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        planets: &PlanetRegistry,
        biomes: &BiomeRegistry,
        vegetation: &VegetationRegistry,
        pois: &PoiRegistry,
        creatures: &CreatureRegistry,
        behaviors: &BehaviorTreeRegistry,
        active_planet: PlanetDef,
        game_mode: GameMode,
        spawn_area: SpawnArea,
        mut resume: Option<ResumeSnapshot>,
    ) -> Self {
        let mut remaining_chunks: VecDeque<_> =
            GameWorld::spawn_area_chunk_coords(&active_planet, spawn_area)
                .into_iter()
                .rev()
                .collect();
        let mut saved = FxHashMap::default();
        if let Some(snapshot) = &mut resume {
            // The save also contains terrain outside the spawn area. Restore
            // those coordinates once, after the chunks around the spawn.
            let mut queued: FxHashSet<_> = remaining_chunks.iter().copied().collect();
            for record in std::mem::take(&mut snapshot.chunks) {
                if queued.insert(record.coord) {
                    remaining_chunks.push_back(record.coord);
                }
                saved.insert(record.coord, record);
            }
        }
        let total_steps = remaining_chunks.len();
        assert!(total_steps > 0, "spawn area chunk list must not be empty");
        Self::Terrain(Box::new(SpawnLoader {
            // The final step reconstructs the first view of the loaded world.
            state: LoadingState::with_total(LoadingPhase::GenerateWorld, total_steps + 1),
            world: GameWorld::new(
                planets.clone(),
                biomes.clone(),
                vegetation.clone(),
                pois.clone(),
                creatures.clone(),
                behaviors.clone(),
            ),
            source: Arc::new(SpawnTerrain {
                planet: active_planet,
                biomes: biomes.clone(),
                vegetation: vegetation.clone(),
                pois: pois.clone(),
                saved,
            }),
            game_mode,
            remaining_chunks,
            pending: VecDeque::new(),
            resume,
        }))
    }

    #[must_use]
    pub fn state(&self) -> &LoadingState {
        match self {
            Self::Terrain(terrain) => &terrain.state,
            Self::View { state, .. } => state,
        }
    }

    pub fn submitted_view(
        &mut self,
        render: (u32, u32),
        output: (u32, u32),
        sampling: f32,
    ) -> Option<impl FnOnce() + Send + 'static + use<>> {
        let Self::View { view, .. } = self else {
            return None;
        };
        view.submitted(render, output, sampling)
    }

    pub fn reset_view(&mut self) {
        if let Self::View { view, .. } = self {
            *view = InitialView::default();
        }
    }

    fn advance(&mut self) -> anyhow::Result<bool> {
        match self {
            Self::Terrain(loader) => {
                loader.advance()?;
                Ok(loader.pending.is_empty() && loader.remaining_chunks.is_empty())
            }
            Self::View { state, view, .. } => {
                state.advance();
                let Some(rx) = &view.completion else {
                    return Ok(false);
                };
                match rx.try_recv() {
                    Ok(()) => Ok(true),
                    Err(flume::TryRecvError::Empty) => Ok(false),
                    Err(flume::TryRecvError::Disconnected) => {
                        anyhow::bail!("initial view submission lost its completion callback")
                    }
                }
            }
        }
    }
}

impl SpawnLoader {
    pub(crate) fn active_planet(&self) -> &PlanetDef {
        &self.source.planet
    }

    pub(crate) fn observer(&self) -> Option<WorldPos> {
        self.resume
            .as_ref()
            .map(|snapshot| snapshot.player.position)
            .or(self.source.planet.spawn_point)
    }

    fn advance(&mut self) -> anyhow::Result<()> {
        self.state.advance();
        // Drain at most one chunk per worker per frame. One more wave may
        // finish while the renderer packs the first, even at a low frame cap.
        let batch = rayon::current_num_threads();
        for _ in 0..batch {
            let Some(next) = self.pending.front() else {
                break;
            };
            let chunk = match next.try_recv() {
                Ok(result) => result?,
                Err(flume::TryRecvError::Empty) => break,
                Err(flume::TryRecvError::Disconnected) => {
                    anyhow::bail!("terrain worker stopped before returning its chunk")
                }
            };
            self.pending.pop_front();
            if self.source.saved.contains_key(&chunk.coord()) {
                self.world.insert_saved_chunk(chunk);
            } else {
                self.world.insert_generated_chunk(chunk);
            }
        }
        while self.pending.len() < batch * 2 {
            let Some(coord) = self.remaining_chunks.pop_front() else {
                break;
            };
            let source = Arc::clone(&self.source);
            let (tx, rx) = flume::bounded(1);
            self.pending.push_back(rx);
            rayon::spawn_fifo(move || {
                if !tx.is_disconnected() {
                    let _ = tx.try_send(source.load(coord));
                }
            });
        }
        self.state.set_completed_steps(self.world.len());
        Ok(())
    }
}

#[derive(Debug)]
pub struct CosmosApp {
    pub screen: AppScreen,
    pub planets: PlanetRegistry,
    pub biomes: BiomeRegistry,
    pub vegetation: VegetationRegistry,
    pub pois: PoiRegistry,
    pub items: ItemRegistry,
    pub materials: MaterialRegistry,
    pub machines: MachineRegistry,
    pub recipes: RecipeRegistry,
    pub achievements: AchievementRegistry,
    pub creatures: CreatureRegistry,
    pub behaviors: BehaviorTreeRegistry,
    pub localizer: Localizer,
    pub save_dir: PathBuf,
    pub settings: AppSettings,
    settings_path: PathBuf,
    pub local_identity: LocalIdentity,
    identity_path: PathBuf,
    pub friends: FriendList,
    friends_path: PathBuf,
    session_started_at: Option<Instant>,
    paused_session: Option<Box<InGameSession>>,
    reference_screenshot_requested: bool,
    remote_session_active: bool,
    pending_remote_launch: Option<RemoteSessionLaunch>,
    pending_host_bind: Option<SocketAddr>,
    in_game_remote_loading_phase: Option<LoadingPhase>,
}

impl CosmosApp {
    #[must_use]
    pub fn bootstrap() -> Self {
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let save_dir = save::default_singleplayer_save_dir();
        let settings_path = default_settings_path();
        let settings = AppSettings::load_or_default(&settings_path).expect("load app settings");
        let identity_path = default_identity_path();
        let local_identity =
            LocalIdentity::load_or_generate(&identity_path).expect("load local identity");
        let friends_path = default_friends_path();
        let friends = FriendList::load_or_default(&friends_path).expect("load friend list");
        let menu = StartMenuState::default();
        let mut app = Self {
            screen: AppScreen::StartMenu(menu),
            planets,
            biomes,
            vegetation,
            pois,
            items,
            materials,
            machines,
            recipes,
            achievements,
            creatures,
            behaviors,
            localizer: Localizer::load(settings.language),
            save_dir,
            settings,
            settings_path,
            local_identity,
            identity_path,
            friends,
            friends_path,
            session_started_at: None,
            paused_session: None,
            reference_screenshot_requested: false,
            remote_session_active: false,
            pending_remote_launch: None,
            pending_host_bind: None,
            in_game_remote_loading_phase: None,
        };
        if let AppScreen::StartMenu(menu) = &mut app.screen {
            menu.set_default_player_name(app.local_identity.short_code());
        }
        app.refresh_start_menu_saves();
        app
    }

    pub fn advance_loading(&mut self) {
        let AppScreen::Loading(loading) = &mut self.screen else {
            return;
        };
        match loading.advance() {
            Ok(false) => return,
            Ok(true) => {}
            Err(error) => {
                tracing::error!(?error, "could not load the spawn area");
                self.return_to_start_menu();
                return;
            }
        }
        match std::mem::replace(&mut self.screen, AppScreen::Exiting) {
            AppScreen::Loading(LoadingSession::Terrain(loader)) => {
                let mut session = InGameSession::new(
                    loader.world,
                    loader.source.planet.clone(),
                    loader.game_mode,
                    self.items.clone(),
                    self.materials.clone(),
                    self.machines.clone(),
                    self.recipes.clone(),
                    self.achievements.clone(),
                );
                if let Some(snapshot) = loader.resume {
                    snapshot.restore_session(&mut session);
                }
                self.screen = AppScreen::Loading(LoadingSession::View {
                    state: loader.state,
                    session: Box::new(session),
                    view: InitialView::default(),
                });
            }
            AppScreen::Loading(LoadingSession::View { session, .. }) => {
                self.session_started_at = Some(Instant::now());
                self.screen = AppScreen::InGame(*session);
            }
            _ => unreachable!("loading screen swapped during loading completion"),
        }
    }

    /// Start a new singleplayer world immediately, as if the player had
    /// picked the mode and pressed New Game.
    ///
    /// Exists so the client can be launched straight into a world — for a
    /// smoke test, a screenshot, or a developer skipping the menu — without
    /// anything having to synthesise key events.
    pub fn start_new_game(&mut self, mode: GameMode) {
        let AppScreen::StartMenu(menu) = &mut self.screen else {
            panic!("a new game can only be started from the start menu");
        };
        menu.select_mode(mode);
        menu.select(StartMenuAction::NewGame);
        self.activate_menu_selection();
    }

    pub fn activate_menu_selection(&mut self) {
        let (selected, selected_mode) = match &self.screen {
            AppScreen::StartMenu(menu) => (menu.selected(), menu.selected_mode()),
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => return,
        };

        let next_screen = match selected {
            StartMenuAction::NewGame => self.activate_new_game(selected_mode),
            StartMenuAction::Continue => match self.activate_continue(selected_mode) {
                Some(screen) => screen,
                None => return,
            },
            StartMenuAction::HostGame => match self.activate_host_game() {
                Some(screen) => screen,
                None => return,
            },
            StartMenuAction::JoinServer => match self.activate_join_server() {
                Some(screen) => screen,
                None => return,
            },
            StartMenuAction::Settings => AppScreen::Settings(SettingsScreenState::default()),
            StartMenuAction::Exit => AppScreen::Exiting,
        };
        self.screen = next_screen;
    }

    fn activate_new_game(&mut self, selected_mode: GameMode) -> AppScreen {
        let active_planet = self
            .planets
            .get_by_name("start")
            .expect("missing start planet definition")
            .clone();
        let save_name = match &self.screen {
            AppScreen::StartMenu(menu) => save::next_default_save_name(menu.save_slots()),
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => unreachable!("new game can only start from menu"),
        };
        self.save_dir = save::create_save_slot(&save_name, active_planet.seed, selected_mode)
            .expect("create save slot");
        AppScreen::Loading(LoadingSession::new(
            &self.planets,
            &self.biomes,
            &self.vegetation,
            &self.pois,
            &self.creatures,
            &self.behaviors,
            active_planet,
            selected_mode,
            self.settings.render_distance.spawn_area(),
            None,
        ))
    }

    fn activate_continue(&mut self, selected_mode: GameMode) -> Option<AppScreen> {
        let selected_save_dir = match &mut self.screen {
            AppScreen::StartMenu(menu) if !menu.save_browser_open() => {
                menu.open_save_browser();
                return None;
            }
            AppScreen::StartMenu(menu) if !menu.continue_available() => {
                return None;
            }
            AppScreen::StartMenu(menu) => menu
                .selected_save()
                .map(|save| save.save_dir.clone())
                .expect("continue selected without a highlighted save"),
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => unreachable!("continue can only start from menu"),
        };
        self.save_dir = selected_save_dir;
        let snapshot = save::load_singleplayer_snapshot(&self.save_dir)
            .expect("load singleplayer save snapshot")
            .expect("continue selected without save data");
        let active_planet = self
            .planets
            .get_by_name("start")
            .expect("missing start planet definition")
            .clone();
        Some(AppScreen::Loading(LoadingSession::new(
            &self.planets,
            &self.biomes,
            &self.vegetation,
            &self.pois,
            &self.creatures,
            &self.behaviors,
            active_planet,
            selected_mode,
            self.settings.render_distance.spawn_area(),
            Some(snapshot),
        )))
    }

    fn activate_host_game(&mut self) -> Option<AppScreen> {
        let (display_name, port) = match &mut self.screen {
            AppScreen::StartMenu(menu) => {
                let display_name = match DisplayName::new(menu.player_name_buffer()) {
                    Ok(display_name) => display_name,
                    Err(error) => {
                        menu.set_network_error(error.to_string());
                        return None;
                    }
                };
                let port = match menu.host_port_buffer().parse::<u16>() {
                    Ok(port) => port,
                    Err(error) => {
                        menu.set_network_error(error.to_string());
                        return None;
                    }
                };
                (display_name, port)
            }
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => unreachable!("host can only start from menu"),
        };
        let active_planet = self
            .planets
            .get_by_name("start")
            .expect("missing start planet definition")
            .clone();
        let launch = Self::host_launch(
            display_name,
            port,
            save::world_database_path(&self.save_dir),
            subscribe_region_from_center(
                active_planet
                    .spawn_point
                    .expect("start planet spawn point missing")
                    .to_chunk_and_local()
                    .0,
                1,
            ),
        );
        Some(AppScreen::RemoteLoading(RemoteLoadingState::new(
            launch,
            LoadingPhase::OpenHost,
        )))
    }

    fn activate_join_server(&mut self) -> Option<AppScreen> {
        let (display_name, server_addr, invitation_code) = match &mut self.screen {
            AppScreen::StartMenu(menu) => {
                let display_name = match DisplayName::new(menu.player_name_buffer()) {
                    Ok(display_name) => display_name,
                    Err(error) => {
                        menu.set_network_error(error.to_string());
                        return None;
                    }
                };
                let server_addr = match menu.server_addr_buffer().parse::<SocketAddr>() {
                    Ok(server_addr) => server_addr,
                    Err(error) => {
                        menu.set_network_error(error.to_string());
                        return None;
                    }
                };
                (display_name, server_addr, menu.normalized_invitation_code())
            }
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => unreachable!("join can only start from menu"),
        };
        Some(AppScreen::RemoteLoading(RemoteLoadingState::new(
            RemoteSessionLaunch::Join(JoinSessionLaunch {
                server_addr,
                player_name: display_name,
                invitation_code,
                session: next_session_id(),
                protocol: cosmos_server::ServerConfig::CURRENT_PROTOCOL,
                region: subscribe_region_from_center(
                    cosmos_core::coord::ChunkCoord { x: 0, y: 0, z: 0 },
                    1,
                ),
            }),
            LoadingPhase::ConnectServer,
        )))
    }

    pub fn return_to_start_menu(&mut self) {
        self.return_to_start_menu_with_thumbnail(None);
    }

    pub fn return_to_start_menu_with_thumbnail(&mut self, thumbnail_jpeg: Option<&[u8]>) {
        let elapsed = self.elapsed_session_time();
        let saved = if let AppScreen::InGame(session) = &self.screen {
            if self.remote_session_active {
                false
            } else {
                save::save_singleplayer_session(&self.save_dir, session, elapsed)
                    .expect("save singleplayer session");
                if let Some(thumbnail_jpeg) = thumbnail_jpeg {
                    save::save_thumbnail_jpeg(&self.save_dir, thumbnail_jpeg)
                        .expect("save singleplayer thumbnail");
                }
                true
            }
        } else {
            false
        };
        let mut menu = StartMenuState::default();
        let _ = saved;
        self.session_started_at = None;
        menu.set_default_player_name(self.local_identity.short_code());
        menu.replace_saves(save::list_save_slots().expect("list save slots"));
        self.screen = AppScreen::StartMenu(menu);
        self.paused_session = None;
        self.remote_session_active = false;
        self.pending_remote_launch = None;
        self.pending_host_bind = None;
        self.in_game_remote_loading_phase = None;
    }

    pub fn prepare_exit_with_thumbnail(&mut self, thumbnail_jpeg: Option<&[u8]>) {
        let elapsed = self.elapsed_session_time();
        if let AppScreen::InGame(session) = &self.screen {
            if !self.remote_session_active {
                save::save_singleplayer_session(&self.save_dir, session, elapsed)
                    .expect("save singleplayer session");
                if let Some(thumbnail_jpeg) = thumbnail_jpeg {
                    save::save_thumbnail_jpeg(&self.save_dir, thumbnail_jpeg)
                        .expect("save singleplayer thumbnail");
                }
            }
            self.session_started_at = None;
        }
        self.screen = AppScreen::Exiting;
        self.remote_session_active = false;
        self.pending_remote_launch = None;
        self.pending_host_bind = None;
        self.in_game_remote_loading_phase = None;
    }

    pub fn apply_settings(&mut self, settings: AppSettings) {
        settings.validate();
        self.localizer = Localizer::load(settings.language);
        self.settings = settings;
        self.persist_settings();
    }

    pub fn open_settings_from_game(&mut self) {
        let prev = std::mem::replace(
            &mut self.screen,
            AppScreen::Settings(SettingsScreenState {
                category: SettingsCategory::Graphics,
                ..SettingsScreenState::default()
            }),
        );
        match prev {
            AppScreen::InGame(session) => {
                self.paused_session = Some(Box::new(session));
            }
            other => {
                self.screen = other;
            }
        }
    }

    pub fn return_from_settings(&mut self) {
        if let Some(session) = self.paused_session.take() {
            self.screen = AppScreen::InGame(*session);
        } else {
            self.return_to_start_menu();
        }
    }

    pub const fn request_reference_screenshot(&mut self) {
        self.reference_screenshot_requested = true;
    }

    pub fn take_reference_screenshot_requested(&mut self) -> bool {
        std::mem::take(&mut self.reference_screenshot_requested)
    }

    pub fn rebind_control(&mut self, action: BindingAction, binding: impl Into<InputBinding>) {
        self.settings.controls.set_binding(action, binding);
        self.persist_settings();
    }

    pub fn rebind_gamepad_control(
        &mut self,
        action: GamepadBindingAction,
        binding: GamepadButtonBinding,
    ) {
        self.settings.gamepad.set_binding(action, binding);
        self.persist_settings();
    }

    fn persist_settings(&self) {
        self.settings
            .save(&self.settings_path)
            .expect("persist app settings");
    }

    fn persist_friends(&self) {
        self.friends
            .save(&self.friends_path)
            .expect("persist friends");
    }

    #[must_use]
    pub fn identity_code_text(&self) -> String {
        self.local_identity.short_code()
    }

    #[must_use]
    pub fn export_identity_mnemonic(&self) -> String {
        self.local_identity.export_mnemonic()
    }

    pub fn import_identity_mnemonic(&mut self, phrase: &str) -> anyhow::Result<Option<PathBuf>> {
        let (identity, backup) =
            LocalIdentity::import_mnemonic_with_backup(phrase, &self.identity_path)?;
        self.local_identity = identity;
        Ok(backup)
    }

    pub fn export_identity_keyfile(&self, dest: &Path) -> anyhow::Result<()> {
        self.local_identity.export_keyfile(dest)
    }

    pub fn import_identity_keyfile(&mut self, source: &Path) -> anyhow::Result<Option<PathBuf>> {
        let (identity, backup) =
            LocalIdentity::import_keyfile_with_backup(source, &self.identity_path)?;
        self.local_identity = identity;
        Ok(backup)
    }

    #[must_use]
    pub const fn friend_count(&self) -> usize {
        self.friends.len()
    }

    #[must_use]
    pub fn friend_code_texts(&self) -> Vec<String> {
        self.friends
            .iter()
            .copied()
            .map(format_short_code)
            .collect()
    }

    pub fn add_friend_code(&mut self, code_text: &str) -> Result<(), String> {
        let code = parse_short_code(code_text).map_err(|error| error.to_string())?;
        if !self.friends.insert(code) {
            return Err("friend-already-added".to_owned());
        }
        self.persist_friends();
        Ok(())
    }

    pub fn remove_friend_code(&mut self, code_text: &str) -> Result<(), String> {
        let code = parse_short_code(code_text).map_err(|error| error.to_string())?;
        if !self.friends.remove(&code) {
            return Err("friend-missing".to_owned());
        }
        self.persist_friends();
        Ok(())
    }

    fn elapsed_session_time(&self) -> Duration {
        self.session_started_at
            .map_or(Duration::ZERO, |started_at| started_at.elapsed())
    }

    pub fn load_selected_save(&mut self) {
        self.activate_menu_selection();
    }

    pub fn rename_selected_save(&mut self) {
        let (save_dir, requested_name) = match &self.screen {
            AppScreen::StartMenu(menu) => (
                menu.selected_save()
                    .map(|save| save.save_dir.clone())
                    .expect("rename requested without a selected save"),
                menu.rename_buffer().to_owned(),
            ),
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => unreachable!("rename only available from start menu"),
        };
        let renamed_dir =
            save::rename_save_slot(&save_dir, &requested_name).expect("rename save slot");
        if self.save_dir == save_dir {
            self.save_dir = renamed_dir;
        }
        self.refresh_start_menu_saves();
    }

    pub fn delete_selected_save(&mut self) {
        let save_dir = match &self.screen {
            AppScreen::StartMenu(menu) => menu
                .selected_save()
                .map(|save| save.save_dir.clone())
                .expect("delete requested without a selected save"),
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => unreachable!("delete only available from start menu"),
        };
        save::delete_save_slot(&save_dir).expect("delete save slot");
        self.refresh_start_menu_saves();
    }

    pub fn export_selected_save(&self) {
        let (save_dir, default_name) = match &self.screen {
            AppScreen::StartMenu(menu) => {
                let save = menu
                    .selected_save()
                    .expect("export requested without a selected save");
                (
                    save.save_dir.clone(),
                    save::archive_file_name(&save.directory_name),
                )
            }
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => unreachable!("export only available from start menu"),
        };
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Cosmos save archive", &["zip"])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        let path = save::normalize_archive_path(path);
        save::export_save_slot(&save_dir, &path).expect("export save slot");
    }

    pub fn import_save_archive(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Cosmos save archive", &["zip"])
            .pick_file()
        else {
            return;
        };
        let imported_dir = save::import_save_slot(&path).expect("import save slot");
        self.refresh_start_menu_saves();
        if let AppScreen::StartMenu(menu) = &mut self.screen {
            menu.select(StartMenuAction::Continue);
            menu.open_save_browser();
            let index = menu
                .save_slots()
                .iter()
                .position(|save| save.save_dir == imported_dir)
                .expect("imported save is missing from refreshed start menu");
            menu.select_save(index);
        }
    }

    #[must_use]
    pub fn remote_loading_launch(&self) -> Option<RemoteSessionLaunch> {
        match &self.screen {
            AppScreen::InGame(_) => self.pending_remote_launch.clone(),
            AppScreen::RemoteLoading(state) => Some(state.launch().clone()),
            AppScreen::StartMenu(_)
            | AppScreen::Loading(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => None,
        }
    }

    pub fn set_remote_loading_phase(&mut self, phase: LoadingPhase) {
        match &mut self.screen {
            AppScreen::InGame(_) if self.pending_remote_launch.is_some() => {
                self.in_game_remote_loading_phase = Some(phase);
            }
            AppScreen::RemoteLoading(state) => state.set_phase(phase),
            AppScreen::InGame(_)
            | AppScreen::StartMenu(_)
            | AppScreen::Loading(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => {
                panic!("remote loading phase can only update during remote loading")
            }
        }
    }

    pub fn enter_remote_game(&mut self, game_mode: GameMode) {
        let active_planet = self
            .planets
            .get_by_name("start")
            .expect("missing start planet definition")
            .clone();
        let world = GameWorld::new(
            self.planets.clone(),
            self.biomes.clone(),
            self.vegetation.clone(),
            self.pois.clone(),
            self.creatures.clone(),
            self.behaviors.clone(),
        );
        let mut session = InGameSession::new(
            world,
            active_planet,
            game_mode,
            self.items.clone(),
            self.materials.clone(),
            self.machines.clone(),
            self.recipes.clone(),
            self.achievements.clone(),
        );
        session.configure_as_remote_client(self.local_identity.code());
        self.remote_session_active = true;
        self.session_started_at = Some(Instant::now());
        self.pending_remote_launch = None;
        self.in_game_remote_loading_phase = None;
        self.screen = AppScreen::InGame(session);
    }

    #[must_use]
    pub fn can_host_current_session(&self) -> bool {
        matches!(
            &self.screen,
            AppScreen::InGame(session) if session.server_mode() == ServerModeKind::Singleplayer
        ) && !self.remote_session_active
    }

    /// Transitions the active local session from [`ServerModeKind::Singleplayer`] to
    /// [`ServerModeKind::Host`] in place, binding `0.0.0.0:DEFAULT_HOST_PORT` on the live
    /// `cosmos-engine` runtime without flushing to disk, wiping memory, or degrading local movement.
    pub fn host_current_session(&mut self) {
        assert!(
            self.can_host_current_session(),
            "host current session requires a local in-game session"
        );
        let AppScreen::InGame(session) = &mut self.screen else {
            panic!("host current session requires in-game screen");
        };
        session.set_host_mode(true);
        self.pending_host_bind = Some(SocketAddr::from(([0, 0, 0, 0], DEFAULT_HOST_PORT)));
    }

    #[cfg(test)]
    #[must_use]
    pub const fn pending_host_bind(&self) -> Option<SocketAddr> {
        self.pending_host_bind
    }

    pub const fn take_pending_host_bind(&mut self) -> Option<SocketAddr> {
        self.pending_host_bind.take()
    }

    pub fn complete_remote_loading(&mut self) {
        self.pending_remote_launch = None;
        self.in_game_remote_loading_phase = None;
    }

    #[must_use]
    pub const fn in_game_remote_loading_phase(&self) -> Option<LoadingPhase> {
        self.in_game_remote_loading_phase
    }

    #[must_use]
    pub const fn remote_session_active(&self) -> bool {
        self.remote_session_active
    }

    fn refresh_start_menu_saves(&mut self) {
        let saves = save::list_save_slots().expect("list save slots");
        if let AppScreen::StartMenu(menu) = &mut self.screen {
            menu.replace_saves(saves);
        }
    }

    fn host_launch(
        player_name: DisplayName,
        port: u16,
        storage_path: PathBuf,
        region: cosmos_net::SubscribeRegion,
    ) -> RemoteSessionLaunch {
        RemoteSessionLaunch::Host(HostSessionLaunch {
            bind_addr: SocketAddr::from(([0, 0, 0, 0], port)),
            storage_path,
            player_name,
            session: next_session_id(),
            protocol: cosmos_server::ServerConfig::CURRENT_PROTOCOL,
            region,
        })
    }
}

fn next_session_id() -> cosmos_net::SessionId {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock is before unix epoch")
        .as_millis();
    cosmos_net::SessionId(u64::try_from(millis).expect("unix epoch milliseconds overflowed u64"))
}

#[cfg(test)]
pub mod tests {
    use tempfile::TempDir;

    use super::{AppScreen, CosmosApp};
    use crate::game_mode::GameMode;
    use crate::i18n::{Language, Localizer};
    use crate::identity::{FriendList, LocalIdentity};
    use crate::ingame::InGameSession;
    use crate::menu::{DEFAULT_HOST_PORT, StartMenuAction, StartMenuState};
    use crate::network_session::RemoteSessionLaunch;
    use crate::save;
    use crate::settings::AppSettings;
    use cosmos_compiled_assets as compiled_assets;
    use cosmos_planet::{GameWorld, SpawnArea};

    #[test]
    fn initial_view_uses_the_cheapest_observed_coverage() {
        let mut view = super::InitialView::default();
        let output = (3840, 2160);
        let half = (1920, 1080);
        let third = (1280, 720);
        for _ in 0..3 {
            assert!(view.submitted(half, output, 1.0).is_none());
        }
        // Fresh timings can arrive while the prior callback is in flight.
        let stale = view.submitted(half, output, 1.0).unwrap();
        for _ in 0..8 {
            assert!(view.submitted(third, output, 1.0).is_none());
        }
        let full_sampling = view.submitted(third, output, 1.0).unwrap();
        // A new sampling low at the same resolution restarts coverage.
        // Repeated recovery and retreat to that low must still finish.
        for i in 0..8 {
            let density = if i % 2 == 0 { 0.5 } else { 0.55 };
            assert!(view.submitted(third, output, density).is_none());
        }
        let ready = view.submitted(third, output, 0.5).unwrap();
        let rx = view.completion.as_ref().unwrap();
        stale();
        full_sampling();
        assert!(rx.is_empty());
        ready();
        assert_eq!(rx.try_recv(), Ok(()));
    }

    #[test]
    fn fixed_resolution_needs_a_reprojected_frame_even_at_native_size() {
        let mut view = super::InitialView::default();
        let native = (1280, 720);
        assert!(view.submitted(native, native, 1.0).is_none());
        assert!(view.submitted(native, native, 1.0).is_some());
    }

    pub fn test_app(save_dir: &std::path::Path) -> CosmosApp {
        let planets = compiled_assets::planets();
        let biomes = compiled_assets::biomes();
        let vegetation = compiled_assets::vegetation();
        let pois = compiled_assets::pois();
        let items = compiled_assets::items();
        let materials = compiled_assets::materials();
        let machines = compiled_assets::machines();
        let recipes = compiled_assets::recipes();
        let achievements = compiled_assets::achievements();
        let creatures = compiled_assets::creatures();
        let behaviors = compiled_assets::behaviors();
        let settings = AppSettings::default();
        let mut menu = StartMenuState::default();
        let local_identity = LocalIdentity::from_secret_bytes([3; 32]);
        menu.set_default_player_name(local_identity.code().to_string());
        CosmosApp {
            screen: AppScreen::StartMenu(menu),
            planets,
            biomes,
            vegetation,
            pois,
            items,
            materials,
            machines,
            recipes,
            achievements,
            creatures,
            behaviors,
            localizer: Localizer::load(Language::English),
            save_dir: save_dir.to_path_buf(),
            settings,
            settings_path: std::path::PathBuf::from("settings.toml"),
            local_identity,
            identity_path: save_dir.join("identity.key"),
            friends: FriendList::default(),
            friends_path: std::path::PathBuf::from("friends.toml"),
            session_started_at: None,
            paused_session: None,
            reference_screenshot_requested: false,
            remote_session_active: false,
            pending_remote_launch: None,
            pending_host_bind: None,
            in_game_remote_loading_phase: None,
        }
    }

    pub fn test_session(app: &CosmosApp) -> InGameSession {
        let active_planet = app
            .planets
            .get_by_name("start")
            .expect("start planet definition")
            .clone();
        let mut world = GameWorld::new(
            app.planets.clone(),
            app.biomes.clone(),
            app.vegetation.clone(),
            app.pois.clone(),
            app.creatures.clone(),
            app.behaviors.clone(),
        );
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            app.items.clone(),
            app.materials.clone(),
            app.machines.clone(),
            app.recipes.clone(),
            app.achievements.clone(),
        )
    }

    #[test]
    fn host_current_session_upgrades_in_place_without_disk_reload_or_loopback() {
        let tempdir = TempDir::new().expect("create tempdir");
        let save_dir = tempdir.path().join("slot");
        let mut app = test_app(&save_dir);
        let mut session = test_session(&app);
        session.set_world_tick(420);
        let expected_pos = session.player_position();
        app.screen = AppScreen::InGame(session);

        app.host_current_session();

        let AppScreen::InGame(session) = &app.screen else {
            panic!("hosting current session must remain in-game");
        };
        assert_eq!(session.server_mode(), cosmos_engine::ServerModeKind::Host);
        assert!(
            !session.is_remote(),
            "in-place host must preserve local authoritative movement"
        );
        assert_eq!(session.world_tick(), 420);
        assert_eq!(session.player_position(), expected_pos);
        assert!(!app.can_host_current_session());
        assert!(
            !save::world_database_path(&save_dir).exists(),
            "in-place host transition must not flush/reload via disk"
        );
        assert_eq!(
            app.pending_host_bind(),
            Some(std::net::SocketAddr::from((
                [0, 0, 0, 0],
                DEFAULT_HOST_PORT
            )))
        );
        assert!(app.remote_loading_launch().is_none());
        assert_eq!(app.in_game_remote_loading_phase(), None);
    }

    #[test]
    fn menu_host_game_uses_current_save_database() {
        let tempdir = TempDir::new().expect("create tempdir");
        let save_dir = tempdir.path().join("slot");
        let mut app = test_app(&save_dir);
        let AppScreen::StartMenu(menu) = &mut app.screen else {
            panic!("test app must start on start menu");
        };
        menu.select(StartMenuAction::HostGame);
        menu.player_name_buffer_mut().push_str("hoster");

        app.activate_menu_selection();

        let AppScreen::RemoteLoading(state) = &app.screen else {
            panic!("menu host action must enter remote loading");
        };
        let RemoteSessionLaunch::Host(config) = state.launch() else {
            panic!("menu host action must create host launch");
        };
        assert_eq!(config.storage_path, save::world_database_path(&save_dir));
        assert_eq!(
            config.bind_addr,
            std::net::SocketAddr::from(([0, 0, 0, 0], DEFAULT_HOST_PORT))
        );
    }

    #[test]
    fn join_server_forwards_invitation_code_and_pause_settings_preserves_session() {
        let tempdir = TempDir::new().expect("create tempdir");
        let save_dir = tempdir.path().join("slot");
        let mut app = test_app(&save_dir);
        if let AppScreen::StartMenu(menu) = &mut app.screen {
            menu.select(StartMenuAction::JoinServer);
            menu.player_name_buffer_mut().push_str("guest");
            menu.invitation_code_buffer_mut().push_str("INV-9988");
        }
        app.activate_menu_selection();
        let AppScreen::RemoteLoading(state) = &app.screen else {
            panic!("join action must enter remote loading");
        };
        let RemoteSessionLaunch::Join(join) = state.launch() else {
            panic!("join action must produce Join launch");
        };
        assert_eq!(join.invitation_code.as_deref(), Some("INV-9988"));

        app.screen = AppScreen::InGame(test_session(&app));
        app.open_settings_from_game();
        assert!(matches!(app.screen, AppScreen::Settings(_)));
        app.return_from_settings();
        assert!(matches!(app.screen, AppScreen::InGame(_)));
    }
}
