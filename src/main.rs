mod app;
mod camera;
mod i18n;
mod import;
mod ingame;
mod loading;
mod menu;
mod menu_view;
mod interaction;
mod render_bridge;
mod runtime;

use app::CosmosApp;
use runtime::ClientRuntime;

fn main() {
    tracing_subscriber::fmt::init();
    let app = CosmosApp::bootstrap();
    ClientRuntime::new(app)
        .run()
        .expect("client runtime exited with error");
}
