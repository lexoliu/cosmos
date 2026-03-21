use cosmos_core::coord::{ChunkCoord, WorldPos};
use cosmos_planet::{generate_chunk, PlanetDef, PlanetRegistry};
use cosmos_voxel::VoxelWorld;

use crate::menu::{StartMenuAction, StartMenuState};

#[derive(Debug)]
pub enum AppScreen {
    StartMenu(StartMenuState),
    InGame { world: VoxelWorld, active_planet: PlanetDef },
    Settings,
    Exiting,
}

#[derive(Debug)]
pub struct CosmosApp {
    pub screen: AppScreen,
    pub planets: PlanetRegistry,
}

impl CosmosApp {
    #[must_use]
    pub fn bootstrap() -> Self {
        let planets = PlanetRegistry::from_toml_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/planets.toml")))
            .expect("failed to parse assets/planets.toml");
        Self {
            screen: AppScreen::StartMenu(StartMenuState::default()),
            planets,
        }
    }

    #[must_use]
    pub fn render_preset(&self) -> u32 {
        match &self.screen {
            AppScreen::StartMenu(_) => 0,
            AppScreen::InGame { world, .. } => {
                let voxel = world.get_voxel(WorldPos { x: 0, y: 0, z: 0 });
                if voxel.material != 0 { 1 } else { 0 }
            }
            AppScreen::Settings | AppScreen::Exiting => 0,
        }
    }

    pub fn activate_menu_selection(&mut self) {
        let selected = match &self.screen {
            AppScreen::StartMenu(menu) => menu.selected(),
            AppScreen::InGame { .. } | AppScreen::Settings | AppScreen::Exiting => return,
        };

        self.screen = match selected {
            StartMenuAction::SinglePlayer => {
                let active_planet = self
                    .planets
                    .get_by_name("start")
                    .expect("missing start planet definition")
                    .clone();
                AppScreen::InGame {
                    world: bootstrap_test_world(&active_planet),
                    active_planet,
                }
            }
            StartMenuAction::MultiPlayer => AppScreen::StartMenu(StartMenuState::default()),
            StartMenuAction::Settings => AppScreen::Settings,
            StartMenuAction::Quit => AppScreen::Exiting,
        };
    }
}

fn bootstrap_test_world(planet: &PlanetDef) -> VoxelWorld {
    let mut world = VoxelWorld::new();
    let spawn = planet.spawn_point.expect("start planet must define spawn_point");
    let (spawn_chunk, _) = spawn.to_chunk_and_local();

    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let coord = ChunkCoord {
                    x: spawn_chunk.x + dx,
                    y: spawn_chunk.y + dy,
                    z: spawn_chunk.z + dz,
                };
                let chunk = generate_chunk(planet, coord);
                world.insert_chunk(chunk);
            }
        }
    }

    world
}
