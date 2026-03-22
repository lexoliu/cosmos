use cosmos_core::coord::WorldPos;
use cosmos_planet::{PlanetDef, PlanetRegistry};

use crate::i18n::{Language, Localizer};
use crate::loading::{LoadingPhase, LoadingState};
use crate::menu::{StartMenuAction, StartMenuState};
use crate::world::GameWorld;

#[derive(Debug)]
pub enum AppScreen {
    StartMenu(StartMenuState),
    Loading(LoadingState),
    InGame { world: GameWorld, active_planet: PlanetDef },
    Settings,
    Exiting,
}

#[derive(Debug)]
pub struct CosmosApp {
    pub screen: AppScreen,
    pub planets: PlanetRegistry,
    pub localizer: Localizer,
}

impl CosmosApp {
    #[must_use]
    pub fn bootstrap() -> Self {
        let planets = PlanetRegistry::from_toml_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/planets.toml")))
            .expect("failed to parse assets/planets.toml");
        Self {
            screen: AppScreen::StartMenu(StartMenuState::default()),
            planets,
            localizer: Localizer::load(Language::English),
        }
    }

    #[must_use]
    pub fn spawn_point(&self) -> Option<WorldPos> {
        match &self.screen {
            AppScreen::InGame { active_planet, .. } => active_planet.spawn_point,
            AppScreen::StartMenu(_) | AppScreen::Loading(_) | AppScreen::Settings | AppScreen::Exiting => None,
        }
    }

    #[must_use]
    pub fn render_preset(&mut self) -> u32 {
        match &mut self.screen {
            AppScreen::StartMenu(_) => 0,
            AppScreen::Loading(state) => {
                state.advance();
                0
            }
            AppScreen::InGame { world, .. } => {
                let voxel = world.get_voxel_lazy(WorldPos { x: 0, y: 0, z: 0 });
                if voxel.material != 0 { 1 } else { 0 }
            }
            AppScreen::Settings | AppScreen::Exiting => 0,
        }
    }

    pub fn activate_menu_selection(&mut self) {
        let selected = match &self.screen {
            AppScreen::StartMenu(menu) => menu.selected(),
            AppScreen::Loading(_) | AppScreen::InGame { .. } | AppScreen::Settings | AppScreen::Exiting => return,
        };

        self.screen = AppScreen::Loading(LoadingState::new(LoadingPhase::GenerateWorld));

        self.screen = match selected {
            StartMenuAction::SinglePlayer => {
                let active_planet = self
                    .planets
                    .get_by_name("start")
                    .expect("missing start planet definition")
                    .clone();
                AppScreen::InGame {
                    world: bootstrap_test_world(&self.planets, &active_planet),
                    active_planet,
                }
            }
            StartMenuAction::MultiPlayer => AppScreen::StartMenu(StartMenuState::default()),
            StartMenuAction::Settings => AppScreen::Settings,
            StartMenuAction::Quit => AppScreen::Exiting,
        };
    }

    pub fn set_language(&mut self, language: Language) {
        self.localizer = Localizer::load(language);
    }

    pub fn cycle_language(&mut self) {
        let next = self.localizer.language().next();
        self.set_language(next);
    }
}

fn bootstrap_test_world(planets: &PlanetRegistry, planet: &PlanetDef) -> GameWorld {
    let mut world = GameWorld::new(planets.clone());
    world.prewarm_spawn_area(planet, 1);
    world
}
