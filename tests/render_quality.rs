use cosmos_render::{DynamicResolutionController, QualityPreset, RenderScale};

#[test]
fn quality_preset_defaults_match_expected_ranges() {
    assert_eq!(QualityPreset::Low.default_render_scale().get(), 0.5);
    assert_eq!(QualityPreset::Medium.default_render_scale().get(), 0.67);
    assert_eq!(QualityPreset::High.default_render_scale().get(), 1.0);
    assert_eq!(QualityPreset::Ultra.default_render_scale().get(), 1.0);
}

#[test]
fn dynamic_resolution_adjusts_scale_down_under_load() {
    let mut controller = DynamicResolutionController::with_preset(16.6, QualityPreset::Ultra);
    controller.update_from_frame_time(30.0);
    assert!(controller.render_scale().get() < RenderScale::MAX);
}
