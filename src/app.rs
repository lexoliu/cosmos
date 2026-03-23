use cosmos_core::achievement::AchievementRegistry;
use cosmos_core::coord::WorldPos;
use cosmos_core::material::MaterialRegistry;
use cosmos_planet::{GameWorld, PlanetDef, PlanetRegistry, generate_chunk};

use crate::i18n::{Language, Localizer};
use crate::ingame::InGameSession;
use crate::loading::{LoadingPhase, LoadingState};
use crate::menu::{StartMenuAction, StartMenuState};

#[derive(Debug)]
pub enum AppScreen {
    StartMenu(StartMenuState),
    Loading(LoadingSession),
    InGame(InGameSession),
    Settings,
    Exiting,
}

#[derive(Debug)]
pub struct LoadingSession {
    state: LoadingState,
    world: GameWorld,
    active_planet: PlanetDef,
    remaining_chunks: Vec<cosmos_core::coord::ChunkCoord>,
}

impl LoadingSession {
    #[must_use]
    pub fn new(planets: &PlanetRegistry, active_planet: PlanetDef, radius_chunks: i32) -> Self {
        let remaining_chunks = GameWorld::spawn_area_chunk_coords(&active_planet, radius_chunks);
        let total_steps = remaining_chunks.len();
        assert!(total_steps > 0, "spawn area chunk list must not be empty");
        Self {
            state: LoadingState::with_total(LoadingPhase::GenerateWorld, total_steps),
            world: GameWorld::new(planets.clone()),
            active_planet,
            remaining_chunks,
        }
    }

    pub fn advance(&mut self, steps: usize) {
        assert!(steps > 0, "loading advance steps must be greater than zero");
        self.state.advance();
        let step_count = steps.min(self.remaining_chunks.len());
        let total = self.state.total_steps();
        for _ in 0..step_count {
            let coord = self
                .remaining_chunks
                .pop()
                .expect("loading progress exceeded queued chunks");
            let chunk = generate_chunk(&self.active_planet, coord);
            self.world.insert_generated_chunk(chunk);
        }
        self.state
            .set_completed_steps(total - self.remaining_chunks.len());
    }

    #[must_use]
    pub fn state(&self) -> &LoadingState {
        &self.state
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }

    #[must_use]
    pub fn into_game(self) -> (GameWorld, PlanetDef) {
        assert!(
            self.is_complete(),
            "cannot enter game before loading completes"
        );
        (self.world, self.active_planet)
    }
}

#[derive(Debug)]
pub struct CosmosApp {
    pub screen: AppScreen,
    pub planets: PlanetRegistry,
    pub materials: MaterialRegistry,
    pub achievements: AchievementRegistry,
    pub localizer: Localizer,
}

impl CosmosApp {
    #[must_use]
    pub fn bootstrap() -> Self {
        let planets = PlanetRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/planets.toml"
        )))
        .expect("failed to parse assets/planets.toml");
        let materials = MaterialRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/materials.toml"
        )))
        .expect("failed to parse assets/materials.toml");
        let achievements = AchievementRegistry::from_toml_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/achievements.toml"
        )))
        .expect("failed to parse assets/achievements.toml");
        Self {
            screen: AppScreen::StartMenu(StartMenuState::default()),
            planets,
            materials,
            achievements,
            localizer: Localizer::load(Language::English),
        }
    }

    #[must_use]
    pub fn spawn_point(&self) -> Option<WorldPos> {
        match &self.screen {
            AppScreen::InGame(session) => session.active_planet().spawn_point,
            AppScreen::StartMenu(_)
            | AppScreen::Loading(_)
            | AppScreen::Settings
            | AppScreen::Exiting => None,
        }
    }

    #[must_use]
    pub fn render_preset(&mut self) -> u32 {
        match &mut self.screen {
            AppScreen::StartMenu(_) => 0,
            AppScreen::Loading(session) => {
                session.advance(1);
                if session.is_complete() {
                    let (world, active_planet) =
                        match std::mem::replace(&mut self.screen, AppScreen::Exiting) {
                            AppScreen::Loading(session) => session.into_game(),
                            _ => unreachable!("loading screen swapped during loading completion"),
                        };
                    self.screen = AppScreen::InGame(InGameSession::new(
                        world,
                        active_planet,
                        self.materials.clone(),
                        self.achievements.clone(),
                    ));
                }
                0
            }
            AppScreen::InGame(session) => {
                let voxel = session.world_mut().get_voxel_lazy(WorldPos { x: 0, y: 0, z: 0 });
                if voxel.material != 0 { 1 } else { 0 }
            }
            AppScreen::Settings | AppScreen::Exiting => 0,
        }
    }

    pub fn activate_menu_selection(&mut self) {
        let selected = match &self.screen {
            AppScreen::StartMenu(menu) => menu.selected(),
            AppScreen::Loading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings
            | AppScreen::Exiting => return,
        };

        self.screen = match selected {
            StartMenuAction::SinglePlayer => {
                let active_planet = self
                    .planets
                    .get_by_name("start")
                    .expect("missing start planet definition")
                    .clone();
                AppScreen::Loading(LoadingSession::new(&self.planets, active_planet, 1))
            }
            StartMenuAction::MultiPlayer => AppScreen::StartMenu(StartMenuState::default()),
            StartMenuAction::Settings => AppScreen::Settings,
            StartMenuAction::Quit => AppScreen::Exiting,
        };
    }

    pub fn return_to_start_menu(&mut self) {
        self.screen = AppScreen::StartMenu(StartMenuState::default());
    }

    pub fn set_language(&mut self, language: Language) {
        self.localizer = Localizer::load(language);
    }

    pub fn cycle_language(&mut self) {
        let next = self.localizer.language().next();
        self.set_language(next);
    }
}
