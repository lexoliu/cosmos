//! Cosmos voxel sandbox client binary.

mod app;
mod creature_render;
mod import;
mod render_bridge;
mod runtime;
mod ui;

pub(crate) use cosmos::{
    blueprint, camera, game_mode, i18n, identity, ingame, interaction, loading, menu, menu_view,
    network_session, player, save, scripting, settings, streaming, world_time,
};

use app::CosmosApp;
use clap::Parser;
use game_mode::GameMode;
use runtime::ClientRuntime;

#[derive(Debug, Parser)]
#[command(name = "cosmos", about = "Cosmos client")]
struct Args {
    /// Skip the menu and generate a new singleplayer world straight away.
    ///
    /// Lets the client be launched into a world for a smoke test or a
    /// screenshot without anything having to drive the menu.
    #[arg(long)]
    new_game: bool,

    /// Game mode for `--new-game`.
    #[arg(long, value_enum, default_value_t = GameMode::Survival)]
    mode: GameMode,
}

fn main() {
    tracing_subscriber::fmt::init();
    let args = Args::parse();
    let mut app = CosmosApp::bootstrap();
    if args.new_game {
        app.start_new_game(args.mode);
    }
    ClientRuntime::new(app)
        .run()
        .expect("client runtime exited with error");
}
