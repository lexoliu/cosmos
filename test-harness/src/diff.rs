use std::path::Path;

use anyhow::{Context, bail};

/// Pixel difference statistics between two compared RGB images.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageDiffStats {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Mean absolute difference across all RGB channels.
    pub mean_abs_diff: f32,
    /// Maximum absolute difference observed in any RGB channel.
    pub max_channel_diff: u8,
    /// Count of pixels with at least one differing channel.
    pub differing_pixels: u32,
}

/// Decodes two JPEG images and computes pixel difference statistics.
///
/// # Errors
///
/// Returns an error if either image cannot be opened or their dimensions differ.
pub fn compare_jpeg_paths(
    expected: impl AsRef<Path>,
    actual: impl AsRef<Path>,
) -> anyhow::Result<ImageDiffStats> {
    let expected = image::open(expected.as_ref())
        .with_context(|| format!("open expected image: {}", expected.as_ref().display()))?
        .to_rgb8();
    let actual = image::open(actual.as_ref())
        .with_context(|| format!("open actual image: {}", actual.as_ref().display()))?
        .to_rgb8();

    if expected.dimensions() != actual.dimensions() {
        bail!(
            "image dimensions differ: expected {:?}, actual {:?}",
            expected.dimensions(),
            actual.dimensions()
        );
    }

    let (width, height) = expected.dimensions();
    let mut sum = 0u64;
    let mut max = 0u8;
    let mut differing_pixels = 0u32;

    for (exp, act) in expected.pixels().zip(actual.pixels()) {
        let mut pixel_diff = 0u8;
        for (&expected_channel, &actual_channel) in exp.0.iter().zip(act.0.iter()) {
            let d = expected_channel.abs_diff(actual_channel);
            sum += u64::from(d);
            max = max.max(d);
            pixel_diff = pixel_diff.max(d);
        }
        if pixel_diff != 0 {
            differing_pixels += 1;
        }
    }

    let total_channels = u64::from(width) * u64::from(height) * 3;
    #[expect(
        clippy::cast_precision_loss,
        reason = "channel sums and counts for test images fit comfortably within f32 test tolerances"
    )]
    let mean_abs_diff = sum as f32 / total_channels as f32;
    Ok(ImageDiffStats {
        width,
        height,
        mean_abs_diff,
        max_channel_diff: max,
        differing_pixels,
    })
}

/// Asserts that `stats` fall within the configured mean and max channel diff bounds.
///
/// # Errors
///
/// Returns an error if either threshold is exceeded.
pub fn assert_diff_within(
    stats: ImageDiffStats,
    max_mean_abs_diff: f32,
    max_channel_diff: u8,
) -> anyhow::Result<()> {
    if stats.mean_abs_diff > max_mean_abs_diff {
        bail!(
            "mean abs diff {} exceeds threshold {}",
            stats.mean_abs_diff,
            max_mean_abs_diff
        );
    }
    if stats.max_channel_diff > max_channel_diff {
        bail!(
            "max channel diff {} exceeds threshold {}",
            stats.max_channel_diff,
            max_channel_diff
        );
    }
    Ok(())
}
