use std::path::PathBuf;

use clap::Parser;
use cosmos_test_harness::preset::ScenePreset;

#[derive(Debug, Parser)]
#[command(name = "render_jpeg")]
struct Args {
    out: PathBuf,
    #[arg(default_value_t = 1280)]
    width: u32,
    #[arg(default_value_t = 720)]
    height: u32,
    #[arg(default_value = "voxel")]
    preset: String,
}

fn main() {
    let args = Args::parse();
    let preset = ScenePreset::parse(&args.preset);

    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(cosmos_test_harness::jpeg::render_present_shader_to_jpeg(
        args.out,
        args.width,
        args.height,
        preset,
    ))
    .expect("render jpeg");
}
