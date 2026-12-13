//! Integration tests for application settings persistence and bindings.

use std::fs;

use cosmos::i18n::Language;
use cosmos::settings::{AppSettings, BindingAction, CharacterBinding, GraphicsQuality};
use cosmos_render::RenderScale;
use tempfile::tempdir;

#[test]
fn settings_persist_language_quality_audio_and_bindings() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("settings.toml");
    let mut settings = AppSettings {
        language: Language::SimplifiedChinese,
        graphics_quality: GraphicsQuality::High,
        render_scale: RenderScale::new(0.75),
        vsync_enabled: false,
        fps_cap: Some(120),
        ..AppSettings::default()
    };
    settings.audio.master = 0.55;
    settings.audio.music = 0.25;
    settings.audio.effects = 0.9;
    settings.audio.voice = 0.45;
    settings.audio.ambient = 0.35;
    settings.gameplay.camera_fov_degrees = 72.0;
    settings.gameplay.hints_enabled = false;
    settings.gameplay.coordinates_visible = true;
    settings
        .controls
        .set_binding(BindingAction::OpenChat, CharacterBinding::new('y'));
    settings.controls.set_binding(
        BindingAction::ToggleScriptEditor,
        CharacterBinding::new('o'),
    );

    settings.save(&path).expect("save settings");
    let reloaded = AppSettings::load_or_default(&path).expect("reload settings");

    assert_eq!(reloaded, settings);
    let source = fs::read_to_string(&path).expect("read settings source");
    assert!(source.contains("language = \"SimplifiedChinese\""));
    assert!(source.contains("graphics_quality = \"High\""));
    assert!(source.contains("render_scale = 0.75"));
    assert!(source.contains("vsync_enabled = false"));
    assert!(source.contains("fps_cap = 120"));
    assert!(source.contains("camera_fov_degrees = 72.0"));
}
