use cosmos_core::coord::WorldPos;
use cosmos_core::voxel::Voxel;
use cosmos_voxel::VoxelWorld;

use crate::menu::{StartMenuAction, StartMenuState};

#[derive(Debug)]
pub enum AppScreen {
    StartMenu(StartMenuState),
    InGame { world: VoxelWorld },
    Settings,
    Exiting,
}

#[derive(Debug)]
pub struct CosmosApp {
    pub screen: AppScreen,
}

impl CosmosApp {
    #[must_use]
    pub fn bootstrap() -> Self {
        Self {
            screen: AppScreen::StartMenu(StartMenuState::default()),
        }
    }

    #[must_use]
    pub fn render_preset(&self) -> u32 {
        match &self.screen {
            AppScreen::StartMenu(_) => 0,
            AppScreen::InGame { world } => {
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
            StartMenuAction::SinglePlayer => AppScreen::InGame {
                world: bootstrap_test_world(),
            },
            StartMenuAction::MultiPlayer => AppScreen::StartMenu(StartMenuState::default()),
            StartMenuAction::Settings => AppScreen::Settings,
            StartMenuAction::Quit => AppScreen::Exiting,
        };
    }
}

fn bootstrap_test_world() -> VoxelWorld {
    let mut world = VoxelWorld::new();
    world.set_voxel(
        WorldPos { x: 0, y: 0, z: 0 },
        Voxel {
            material: 1,
            fluid_type: 0,
            fluid_level: 0,
            temperature: 293,
            pressure: 0,
        },
    );
    world
}
