mod app;

use app::CosmosApp;

fn main() {
    tracing_subscriber::fmt::init();
    let app = CosmosApp::bootstrap();
    let _ = app;
}
