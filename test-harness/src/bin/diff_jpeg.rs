//! CLI tool that compares two JPEG images against mean and max channel diff thresholds.

use std::path::PathBuf;

use clap::Parser;

#[derive(Debug, Parser)]
#[command(name = "diff_jpeg")]
struct Args {
    expected: PathBuf,
    actual: PathBuf,
    #[arg(long, default_value_t = 0.0)]
    max_mean_abs_diff: f32,
    #[arg(long, default_value_t = 0)]
    max_channel_diff: u8,
}

fn main() {
    let args = Args::parse();
    let stats = cosmos_test_harness::diff::compare_jpeg_paths(&args.expected, &args.actual)
        .expect("compare jpeg");
    cosmos_test_harness::diff::assert_diff_within(
        stats,
        args.max_mean_abs_diff,
        args.max_channel_diff,
    )
    .expect("jpeg diff outside threshold");
}
