use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::diff::{ImageDiffStats, compare_jpeg_paths};
use crate::jpeg::render_present_shader_to_jpeg;
use crate::preset::ScenePreset;

/// Specification for a golden-image snapshot test case.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotTest {
    /// Identifier of the snapshot test case.
    pub name: &'static str,
    /// Output render width in pixels.
    pub width: u32,
    /// Output render height in pixels.
    pub height: u32,
    /// Scene preset to render.
    pub preset: ScenePreset,
    /// Maximum allowed mean absolute channel difference.
    pub tolerance: f32,
}

/// Outcome of comparing a rendered snapshot against a golden JPEG.
#[derive(Debug, Clone, PartialEq)]
pub enum SnapshotVerdict {
    /// Rendered output matched within [`SnapshotTest::tolerance`].
    Match,
    /// Rendered output differed beyond [`SnapshotTest::tolerance`].
    Mismatch {
        /// Measured image diff statistics.
        stats: ImageDiffStats,
        /// Path where the rendered mismatched JPEG was saved.
        diff_image_path: PathBuf,
    },
}

impl SnapshotTest {
    /// Renders the preset scene and compares it against `golden_path`.
    ///
    /// # Errors
    ///
    /// Returns an error if rendering, JPEG decoding, or file copying fails.
    pub async fn run_against_golden(
        &self,
        golden_path: impl AsRef<Path>,
    ) -> anyhow::Result<SnapshotVerdict> {
        let temp = tempfile::NamedTempFile::new().context("create temporary snapshot file")?;
        let actual_path = temp.path().to_path_buf();
        render_present_shader_to_jpeg(&actual_path, self.width, self.height, self.preset).await?;
        let stats = compare_jpeg_paths(golden_path.as_ref(), &actual_path)?;
        if stats.mean_abs_diff <= self.tolerance {
            Ok(SnapshotVerdict::Match)
        } else {
            let diff_path = actual_path.with_extension("jpg");
            std::fs::copy(&actual_path, &diff_path).with_context(|| {
                format!(
                    "copy mismatched snapshot {} to {}",
                    actual_path.display(),
                    diff_path.display()
                )
            })?;
            Ok(SnapshotVerdict::Mismatch {
                stats,
                diff_image_path: diff_path,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SnapshotTest;
    use crate::preset::ScenePreset;

    #[test]
    fn snapshot_test_debug_fields_are_stable() {
        let test = SnapshotTest {
            name: "clear",
            width: 64,
            height: 64,
            preset: ScenePreset::Clear,
            tolerance: 0.02,
        };

        assert_eq!(test.name, "clear");
        assert_eq!(test.width, 64);
        assert_eq!(test.height, 64);
        assert_eq!(test.preset, ScenePreset::Clear);
        assert!((test.tolerance - 0.02).abs() < f32::EPSILON);
    }
}
