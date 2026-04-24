use crate::app::{AppScreen, CosmosApp};
use crate::i18n::{Language, Localizer};
use crate::settings::{
    BindingAction, CrosshairStyle, GamepadBindingAction, GraphicsQuality, PendingBinding,
};
use crate::ui::visuals::menu_backdrop_frame;
use cosmos_render::{MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES, RenderScale};

pub fn draw_settings(ctx: &egui::Context, app: &mut CosmosApp, localizer: &Localizer) {
    let settings = &localizer.strings().settings;
    let mut draft = app.settings.clone();
    let mut go_back = false;
    let (mut awaiting_binding, mut friend_code_buffer, mut friend_status) = match &app.screen {
        AppScreen::Settings(state) => (
            state.awaiting_binding,
            state.friend_code_buffer.clone(),
            state.friend_status.clone(),
        ),
        AppScreen::StartMenu(_)
        | AppScreen::Loading(_)
        | AppScreen::RemoteLoading(_)
        | AppScreen::InGame(_)
        | AppScreen::Exiting => panic!("settings UI rendered outside settings screen"),
    };
    let mut add_friend = false;
    let mut remove_friend = false;
    let mut remove_friend_code = None;

    egui::CentralPanel::default()
        .frame(menu_backdrop_frame())
        .show(ctx, |ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(60.0);
            ui.heading(&settings.title);
            ui.add_space(12.0);
            ui.label(&settings.language);
            for language in Language::all() {
                ui.radio_value(
                    &mut draft.language,
                    language,
                    app.localizer.language_label(language),
                );
            }
            ui.add_space(12.0);
            ui.heading(&settings.identity);
            ui.monospace(format!(
                "{}: {}",
                settings.identity_code,
                app.identity_code_text()
            ));
            ui.heading(&settings.friends);
            ui.label(format!("{}: {}", settings.friend_count, app.friend_count()));
            ui.horizontal(|ui| {
                ui.label(&settings.friend_code);
                ui.add(egui::TextEdit::singleline(&mut friend_code_buffer).desired_width(300.0));
            });
            ui.horizontal(|ui| {
                if ui.button(&settings.add_friend).clicked() {
                    add_friend = true;
                }
                if ui.button(&settings.remove_friend).clicked() {
                    remove_friend = true;
                }
            });
            let friend_codes = app.friend_code_texts();
            if !friend_codes.is_empty() {
                egui::ScrollArea::vertical()
                    .max_height(120.0)
                    .show(ui, |ui| {
                        for code in &friend_codes {
                            ui.horizontal(|ui| {
                                ui.monospace(code);
                                if ui.small_button(&settings.remove_friend).clicked() {
                                    remove_friend_code = Some(code.clone());
                                }
                            });
                        }
                    });
            }
            if let Some(status) = &friend_status {
                ui.small(status);
            }
            ui.add_space(12.0);
            ui.label(&settings.quality);
            for quality in GraphicsQuality::all() {
                let label = match quality {
                    GraphicsQuality::Standard => &settings.quality_standard,
                    GraphicsQuality::High => &settings.quality_high,
                };
                ui.radio_value(&mut draft.graphics_quality, quality, label);
            }
            let mut render_scale = draft.render_scale.get();
            if ui
                .add(
                    egui::Slider::new(&mut render_scale, RenderScale::MIN..=RenderScale::MAX)
                        .text(&settings.render_scale)
                        .fixed_decimals(2),
                )
                .changed()
            {
                draft.render_scale = RenderScale::new(render_scale);
            }
            ui.checkbox(&mut draft.vsync_enabled, &settings.vsync);
            let mut uncapped = draft.fps_cap.is_none();
            ui.checkbox(&mut uncapped, &settings.uncapped);
            let mut fps_cap = draft.fps_cap.unwrap_or(60);
            let changed = ui
                .add_enabled(
                    !uncapped,
                    egui::Slider::new(&mut fps_cap, 30..=240)
                        .text(&settings.fps_cap)
                        .suffix(" FPS"),
                )
                .changed();
            if uncapped {
                draft.fps_cap = None;
            } else if changed || draft.fps_cap.is_none() {
                draft.fps_cap = Some(fps_cap);
            }
            ui.add_space(12.0);
            ui.heading(&settings.audio);
            ui.add(egui::Slider::new(&mut draft.audio.master, 0.0..=1.0).text(&settings.master_volume));
            ui.add(egui::Slider::new(&mut draft.audio.music, 0.0..=1.0).text(&settings.music_volume));
            ui.add(
                egui::Slider::new(&mut draft.audio.effects, 0.0..=1.0).text(&settings.effects_volume),
            );
            ui.add(egui::Slider::new(&mut draft.audio.voice, 0.0..=1.0).text(&settings.voice_volume));
            ui.add(
                egui::Slider::new(&mut draft.audio.ambient, 0.0..=1.0).text(&settings.ambient_volume),
            );
            ui.add_space(12.0);
            ui.heading(&settings.controls);
            ui.add(
                egui::Slider::new(&mut draft.look.mouse_sensitivity, 0.1..=4.0)
                    .text(&settings.mouse_sensitivity),
            );
            ui.checkbox(&mut draft.look.invert_y, &settings.invert_y);
            ui.add_space(8.0);
            for action in BindingAction::all() {
                let action_label = match action {
                    BindingAction::MoveForward => &settings.move_forward,
                    BindingAction::MoveBackward => &settings.move_backward,
                    BindingAction::MoveLeft => &settings.move_left,
                    BindingAction::MoveRight => &settings.move_right,
                    BindingAction::OpenChat => &settings.open_chat,
                    BindingAction::ToggleScriptEditor => &settings.toggle_script_editor,
                };
                ui.horizontal(|ui| {
                    ui.label(action_label);
                    let button_label = if awaiting_binding == Some(PendingBinding::Keyboard(action)) {
                        settings.press_key.clone()
                    } else {
                        app.settings.controls.binding(action).label()
                    };
                    if ui.button(button_label).clicked() {
                        awaiting_binding = Some(PendingBinding::Keyboard(action));
                    }
                });
            }
            ui.add_space(12.0);
            ui.heading(&settings.gamepad);
            for action in GamepadBindingAction::all() {
                let action_label = match action {
                    GamepadBindingAction::OpenChat => &settings.open_chat,
                    GamepadBindingAction::ToggleScriptEditor => &settings.toggle_script_editor,
                    GamepadBindingAction::InteractTarget => &settings.interact_target,
                    GamepadBindingAction::BreakTarget => &settings.break_target,
                    GamepadBindingAction::QuickbarPrevious => &settings.quickbar_previous,
                    GamepadBindingAction::QuickbarNext => &settings.quickbar_next,
                };
                ui.horizontal(|ui| {
                    ui.label(action_label);
                    let button_label = if awaiting_binding == Some(PendingBinding::Gamepad(action)) {
                        settings.press_button.clone()
                    } else {
                        app.settings.gamepad.binding(action).label().to_owned()
                    };
                    if ui.button(button_label).clicked() {
                        awaiting_binding = Some(PendingBinding::Gamepad(action));
                    }
                });
            }
            ui.add_space(12.0);
            ui.heading(&settings.gameplay);
            ui.checkbox(&mut draft.gameplay.hints_enabled, &settings.hints_enabled);
            ui.checkbox(
                &mut draft.gameplay.coordinates_visible,
                &settings.coordinates_visible,
            );
            ui.add(
                egui::Slider::new(
                    &mut draft.gameplay.camera_fov_degrees,
                    MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES,
                )
                .text(&settings.camera_fov)
                .suffix("°")
                .fixed_decimals(0),
            );
            ui.label(&settings.crosshair_style);
            for style in CrosshairStyle::all() {
                let label = match style {
                    CrosshairStyle::Plus => &settings.crosshair_plus,
                    CrosshairStyle::Dot => &settings.crosshair_dot,
                    CrosshairStyle::Ring => &settings.crosshair_ring,
                };
                ui.radio_value(&mut draft.gameplay.crosshair_style, style, label);
            }
            ui.add_space(12.0);
            ui.heading(&settings.accessibility);
            ui.add(
                egui::Slider::new(&mut draft.accessibility.ui_scale, 0.75..=1.75)
                    .text(&settings.ui_scale),
            );
            ui.add_space(12.0);
            if ui.button(&settings.back).clicked() {
                go_back = true;
            }
        });
    });

    if draft != app.settings {
        app.apply_settings(draft);
    }
    if add_friend || remove_friend || remove_friend_code.is_some() {
        let result = if add_friend {
            app.add_friend_code(&friend_code_buffer)
        } else {
            app.remove_friend_code(
                remove_friend_code
                    .as_deref()
                    .unwrap_or(friend_code_buffer.as_str()),
            )
        };
        friend_status = Some(match result {
            Ok(()) if add_friend => settings.friend_added.clone(),
            Ok(()) => settings.friend_removed.clone(),
            Err(error) if error == "friend-already-added" => settings.friend_already_added.clone(),
            Err(error) if error == "friend-missing" => settings.friend_missing.clone(),
            Err(_) => settings.friend_invalid.clone(),
        });
    }
    if let AppScreen::Settings(state) = &mut app.screen {
        state.awaiting_binding = awaiting_binding;
        state.friend_code_buffer = friend_code_buffer;
        state.friend_status = friend_status;
    }
    if go_back {
        app.return_to_start_menu();
    }
}
