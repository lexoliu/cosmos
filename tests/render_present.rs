use std::path::PathBuf;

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

    let stats = cosmos_test_harness::diff::compare_jpeg_paths(
        "tests/golden/first_voxel.jpg",
        &out,
    )
    .expect("compare jpeg");

    cosmos_test_harness::diff::assert_diff_within(stats, 0.0, 0)
        .expect("first voxel golden mismatch");
}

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

    let stats = cosmos_test_harness::diff::compare_jpeg_paths(
        "tests/golden/large_voxel.jpg",
        &out,
    )
    .expect("compare jpeg");

    cosmos_test_harness::diff::assert_diff_within(stats, 0.0, 0)
        .expect("large voxel golden mismatch");
}
