mod actors;
mod app;
mod camera;
mod game_mode;
mod i18n;
mod identity;
mod import;
mod ingame;
mod interaction;
mod loading;
mod menu;
mod menu_view;
mod network_client;
mod network_session;
mod render_bridge;
mod runtime;
mod save;
mod scripting;
mod settings;
mod ui;

use app::CosmosApp;
use runtime::ClientRuntime;

fn main() {
    tracing_subscriber::fmt::init();
    let app = CosmosApp::bootstrap();
    ClientRuntime::new(app)
        .run()
        .expect("client runtime exited with error");
}
