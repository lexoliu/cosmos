use std::path::PathBuf;

use cosmos_test_harness::preset::ScenePreset;

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args
        .next()
        .map(PathBuf::from)
        .expect("usage: render_jpeg <out.jpg> [width] [height] [preset]");
    let width: u32 = args.next().as_deref().unwrap_or("1280").parse().expect("width");
    let height: u32 = args.next().as_deref().unwrap_or("720").parse().expect("height");
    let preset = ScenePreset::parse(args.next().as_deref().unwrap_or("voxel"));

    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(cosmos_test_harness::jpeg::render_present_shader_to_jpeg(
        out,
        width,
        height,
        preset,
    ))
    .expect("render jpeg");
}
