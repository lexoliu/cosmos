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

/// Counts of pixels whose horizontal neighbour differs by a large step versus
/// a small one, along the silhouette rows of a frame.
///
/// A voxel silhouette rendered at one sample per pixel is a staircase: every
/// boundary pixel jumps the full contrast of the edge. Resolving several
/// samples into each output pixel replaces some of those jumps with partial
/// coverage, so hard steps fall and intermediate values rise. Both have to
/// move for the claim to hold -- a merely blurrier image would raise the
/// intermediates without lowering anything.
fn edge_step_profile(frame: &cosmos_render::PresentedRgbFrame) -> (usize, usize) {
    const HARD_STEP: i32 = 96;
    const SOFT_STEP: i32 = 8;

    let mut hard = 0;
    let mut soft = 0;
    for y in 0..frame.height as usize {
        for x in 1..frame.width as usize {
            let index = (y * frame.width as usize + x) * 3;
            let previous = index - 3;
            let delta = (0..3)
                .map(|channel| {
                    i32::from(frame.rgb[index + channel]) - i32::from(frame.rgb[previous + channel])
                })
                .map(i32::abs)
                .max()
                .expect("three channels");
            if delta >= HARD_STEP {
                hard += 1;
            } else if delta >= SOFT_STEP {
                soft += 1;
            }
        }
    }
    (hard, soft)
}

/// Supersampling is the only anti-aliasing this renderer has -- there is no
/// temporal reprojection to resolve from -- so a render scale above 1.0 has to
/// actually average the extra samples. It is easy to regress into a bilinear
/// tap, which picks two of the samples and throws the rest away, leaving the
/// staircase exactly where it was while costing four times the pixels.
#[test]
fn supersampling_resolves_edges_that_native_rendering_leaves_hard() {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let render = |scale| {
        rt.block_on(cosmos_test_harness::jpeg::render_present_shader_to_frame(
            640,
            360,
            cosmos_test_harness::preset::ScenePreset::FirstVoxel,
            cosmos_render::DEFAULT_CAMERA_FOV_DEGREES,
            scale,
        ))
        .expect("render frame")
    };

    let (native_hard, native_soft) = edge_step_profile(&render(RenderScale::full()));
    let (super_hard, super_soft) = edge_step_profile(&render(RenderScale::new(RenderScale::MAX)));
    assert!(
        super_hard < native_hard,
        "supersampling left as many hard edge steps as native ({super_hard} vs {native_hard}): \
         the present pass is picking samples rather than averaging them"
    );
    assert!(
        super_soft > native_soft,
        "supersampling produced no extra partial-coverage pixels ({super_soft} vs {native_soft})"
    );
}
