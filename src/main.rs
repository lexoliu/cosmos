mod app;
mod menu;

use app::{AppScreen, CosmosApp};

fn main() {
    tracing_subscriber::fmt::init();
    let mut app = CosmosApp::bootstrap();

    if let AppScreen::StartMenu(menu) = &mut app.screen {
        menu.move_next();
        menu.move_prev();
    }

    app.activate_menu_selection();

    match &app.screen {
        AppScreen::StartMenu(menu) => {
            let _ = menu.selected();
        }
        AppScreen::InGame { world } => {
            let _ = world.len();
        }
        AppScreen::Settings | AppScreen::Exiting => {}
    }
}
