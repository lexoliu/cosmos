mod app;
mod menu;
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
