//! The render-scale surface the client actually drives, exercised from outside
//! the crate. `render/src/quality.rs` unit-tests the controller's behaviour;
//! this checks the pieces are exported and hold together as the client uses
//! them, rather than repeating those cases.

use cosmos_render::{DynamicResolutionController, RenderScale};

/// Settings are TOML on disk, so a hand-edited file must not be able to smuggle
/// in a scale the renderer cannot honour.
#[derive(serde::Deserialize)]
struct Graphics {
    render_scale: RenderScale,
}

#[test]
fn a_render_scale_outside_the_supported_range_fails_to_load() {
    let valid: Graphics =
        toml::from_str("render_scale = 0.67").expect("a scale inside the range must load");
    assert!((valid.render_scale.get() - 0.67).abs() < 1e-6);

    // Supersampling is in range now; only past the ceiling is refused.
    assert!(
        toml::from_str::<Graphics>("render_scale = 2.0").is_ok(),
        "supersampling up to the ceiling must load"
    );
    assert!(
        toml::from_str::<Graphics>("render_scale = 3.0").is_err(),
        "a scale above the ceiling must not load"
    );
    assert!(
        toml::from_str::<Graphics>("render_scale = 0.1").is_err(),
        "a scale below the floor must not load"
    );
}

/// The loop the runtime runs every frame: feed the frame time in, take a scale
/// out, and never exceed the player's configured ceiling.
#[test]
fn the_controller_holds_the_players_ceiling_while_reacting_to_load() {
    let ceiling = RenderScale::new(0.8);
    let mut controller = DynamicResolutionController::new(1000.0 / 60.0, ceiling);
    assert_eq!(controller.render_scale(), ceiling);

    for _ in 0..300 {
        controller.update_from_frame_time(50.0);
        assert!(
            controller.render_scale().get() <= ceiling.get(),
            "controller rose above the configured ceiling"
        );
    }
    assert!(controller.render_scale().get() < ceiling.get());

    for _ in 0..300 {
        controller.update_from_frame_time(4.0);
    }
    assert_eq!(
        controller.render_scale(),
        ceiling,
        "headroom should return the scale to the ceiling, not past it"
    );
}
