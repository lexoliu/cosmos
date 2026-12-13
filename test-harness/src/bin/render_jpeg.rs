//! CLI tool that renders a preset headless GPU scene to a JPEG image.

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

    /// Internal render scale. Above 1.0 supersamples and resolves down.
    #[arg(long, default_value_t = 1.0)]
    scale: f32,
}

fn main() {
    let args = Args::parse();
    let preset = ScenePreset::parse(&args.preset);

    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let frame = rt
        .block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            cosmos_test_harness::jpeg::FrameRequest {
                width: args.width,
                height: args.height,
                preset,
                render_scale: cosmos_render::RenderScale::new(args.scale),
                ..cosmos_test_harness::jpeg::FrameRequest::default()
            },
        ))
        .expect("render frame");
    cosmos_test_harness::jpeg::write_rgb_jpeg(&args.out, &frame).expect("write jpeg");
}
