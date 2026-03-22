mod app;
mod camera;
mod i18n;
mod import;
mod loading;
mod menu;
mod menu_view;
mod render_bridge;
mod runtime;
mod world;

use app::CosmosApp;
use runtime::ClientRuntime;

fn main() {
    tracing_subscriber::fmt::init();
    let app = CosmosApp::bootstrap();
    ClientRuntime::new(app)
        .run()
        .expect("client runtime exited with error");
}
