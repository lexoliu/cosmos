#[cfg(target_os = "macos")]
use std::path::PathBuf;

use cosmos_render::{MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES, RenderScale};

#[cfg(target_os = "macos")]
#[test]
fn first_voxel_matches_golden() {
    let out = PathBuf::from("/tmp/cosmos_render_present_test.jpg");
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(cosmos_test_harness::jpeg::render_present_shader_to_jpeg(
        &out,
        640,
        360,
        cosmos_test_harness::preset::ScenePreset::FirstVoxel,
    ))
    .expect("render jpeg");

    let stats = cosmos_test_harness::diff::compare_jpeg_paths("tests/golden/first_voxel.jpg", &out)
        .expect("compare jpeg");

    cosmos_test_harness::diff::assert_diff_within(stats, 0.0, 0)
        .expect("first voxel golden mismatch");
}

#[cfg(target_os = "macos")]
#[test]
fn large_voxel_matches_golden() {
    let out = PathBuf::from("/tmp/cosmos_render_present_large_test.jpg");
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(cosmos_test_harness::jpeg::render_present_shader_to_jpeg(
        &out,
        640,
        360,
        cosmos_test_harness::preset::ScenePreset::LargeVoxel,
    ))
    .expect("render jpeg");

    let stats = cosmos_test_harness::diff::compare_jpeg_paths("tests/golden/large_voxel.jpg", &out)
        .expect("compare jpeg");

    cosmos_test_harness::diff::assert_diff_within(stats, 0.0, 0)
        .expect("large voxel golden mismatch");
}

#[test]
fn first_voxel_changes_when_camera_fov_changes() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let narrow = rt
        .block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            320,
            180,
            cosmos_test_harness::preset::ScenePreset::FirstVoxel,
            MIN_CAMERA_FOV_DEGREES,
            RenderScale::full(),
        ))
        .expect("render narrow fov");
    let wide = rt
        .block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            320,
            180,
            cosmos_test_harness::preset::ScenePreset::FirstVoxel,
            MAX_CAMERA_FOV_DEGREES,
            RenderScale::full(),
        ))
        .expect("render wide fov");

    assert_ne!(narrow.rgb, wide.rgb);
}

#[test]
fn first_voxel_changes_when_render_scale_changes() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let low = rt
        .block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            320,
            180,
            cosmos_test_harness::preset::ScenePreset::FirstVoxel,
            MIN_CAMERA_FOV_DEGREES,
            RenderScale::new(0.5),
        ))
        .expect("render low scale");
    let full = rt
        .block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            320,
            180,
            cosmos_test_harness::preset::ScenePreset::FirstVoxel,
            MIN_CAMERA_FOV_DEGREES,
            RenderScale::full(),
        ))
        .expect("render full scale");

    assert_ne!(low.rgb, full.rgb);
}
