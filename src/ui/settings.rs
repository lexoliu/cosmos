use egui::RichText;

use crate::app::{AppScreen, CosmosApp};
use crate::i18n::{Language, Localizer, SettingsStrings};
use crate::settings::{
    AppSettings, BindingAction, CrosshairStyle, GamepadBindingAction, GraphicsQuality,
    PendingBinding, RenderDistance, SettingsCategory,
};
use crate::ui::visuals::{accent_color, menu_backdrop_frame};
use cosmos_render::{MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES, RenderScale};

pub fn draw_settings(ctx: &egui::Context, app: &mut CosmosApp, localizer: &Localizer) {
    let strings = &localizer.strings().settings;
    let mut draft = app.settings.clone();
    let mut go_back = false;
    let (mut awaiting_binding, mut friend_code_buffer, mut friend_status, mut selected_category) =
        match &app.screen {
            AppScreen::Settings(state) => (
                state.awaiting_binding,
                state.friend_code_buffer.clone(),
                state.friend_status.clone(),
                state.category,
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
                ui.add_space(36.0);
                ui.heading(RichText::new(&strings.title).color(accent_color()));
                ui.add_space(12.0);

                draw_category_tabs(ui, strings, &mut selected_category);

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(8.0);

                let mut category_action = CategoryAction::default();
                egui::ScrollArea::vertical()
                    .auto_shrink([false, true])
                    .max_height(ui.available_height() - 60.0)
                    .show(ui, |ui| {
                        ui.set_max_width(560.0);
                        match selected_category {
                            SettingsCategory::Language => {
                                draw_language(ui, strings, app, &mut draft);
                            }
                            SettingsCategory::Identity => {
                                draw_identity(
                                    ui,
                                    strings,
                                    app,
                                    &mut friend_code_buffer,
                                    &friend_status,
                                    &mut category_action,
                                );
                            }
                            SettingsCategory::Graphics => {
                                draw_graphics(ui, strings, &mut draft);
                            }
                            SettingsCategory::Audio => {
                                draw_audio(ui, strings, &mut draft);
                            }
                            SettingsCategory::Controls => {
                                draw_controls(ui, strings, app, &mut draft, &mut awaiting_binding);
                            }
                            SettingsCategory::Gameplay => {
                                draw_gameplay(ui, strings, &mut draft);
                            }
                            SettingsCategory::Accessibility => {
                                draw_accessibility(ui, strings, &mut draft);
                            }
                        }
                    });

                add_friend = category_action.add_friend;
                remove_friend = category_action.remove_friend;
                remove_friend_code = category_action.remove_friend_code;

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);
                if ui.button(&strings.back).clicked() {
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
            Ok(()) if add_friend => strings.friend_added.clone(),
            Ok(()) => strings.friend_removed.clone(),
            Err(error) if error == "friend-already-added" => strings.friend_already_added.clone(),
            Err(error) if error == "friend-missing" => strings.friend_missing.clone(),
            Err(_) => strings.friend_invalid.clone(),
        });
    }
    if let AppScreen::Settings(state) = &mut app.screen {
        state.awaiting_binding = awaiting_binding;
        state.friend_code_buffer = friend_code_buffer;
        state.friend_status = friend_status;
        state.category = selected_category;
    }
    if go_back {
        app.return_to_start_menu();
    }
}

#[derive(Default)]
struct CategoryAction {
    add_friend: bool,
    remove_friend: bool,
    remove_friend_code: Option<String>,
}

fn category_label<'a>(strings: &'a SettingsStrings, category: SettingsCategory) -> &'a str {
    match category {
        SettingsCategory::Language => &strings.language,
        SettingsCategory::Identity => &strings.identity,
        SettingsCategory::Graphics => &strings.graphics,
        SettingsCategory::Audio => &strings.audio,
        SettingsCategory::Controls => &strings.controls,
        SettingsCategory::Gameplay => &strings.gameplay,
        SettingsCategory::Accessibility => &strings.accessibility,
    }
}

fn draw_category_tabs(
    ui: &mut egui::Ui,
    strings: &SettingsStrings,
    selected: &mut SettingsCategory,
) {
    ui.horizontal_wrapped(|ui| {
        for category in SettingsCategory::ALL {
            let is_selected = *selected == category;
            let label = RichText::new(category_label(strings, category)).strong();
            if ui.selectable_label(is_selected, label).clicked() {
                *selected = category;
            }
        }
    });
}

fn draw_language(
    ui: &mut egui::Ui,
    strings: &SettingsStrings,
    app: &CosmosApp,
    draft: &mut AppSettings,
) {
    ui.label(RichText::new(&strings.language).heading());
    ui.add_space(8.0);
    for language in Language::all() {
        ui.radio_value(
            &mut draft.language,
            language,
            app.localizer.language_label(language),
        );
    }
}

fn draw_identity(
    ui: &mut egui::Ui,
    strings: &SettingsStrings,
    app: &CosmosApp,
    friend_code_buffer: &mut String,
    friend_status: &Option<String>,
    action: &mut CategoryAction,
) {
    ui.label(RichText::new(&strings.identity).heading());
    ui.monospace(format!(
        "{}: {}",
        strings.identity_code,
        app.identity_code_text()
    ));
    ui.add_space(12.0);
    ui.label(RichText::new(&strings.friends).heading());
    ui.label(format!("{}: {}", strings.friend_count, app.friend_count()));
    ui.horizontal(|ui| {
        ui.label(&strings.friend_code);
        ui.add(egui::TextEdit::singleline(friend_code_buffer).desired_width(300.0));
    });
    ui.horizontal(|ui| {
        if ui.button(&strings.add_friend).clicked() {
            action.add_friend = true;
        }
        if ui.button(&strings.remove_friend).clicked() {
            action.remove_friend = true;
        }
    });
    let friend_codes = app.friend_code_texts();
    if !friend_codes.is_empty() {
        egui::ScrollArea::vertical()
            .max_height(160.0)
            .show(ui, |ui| {
                for code in &friend_codes {
                    ui.horizontal(|ui| {
                        ui.monospace(code);
                        if ui.small_button(&strings.remove_friend).clicked() {
                            action.remove_friend_code = Some(code.clone());
                        }
                    });
                }
            });
    }
    if let Some(status) = friend_status {
        ui.add_space(4.0);
        ui.small(status);
    }
}

fn draw_graphics(ui: &mut egui::Ui, strings: &SettingsStrings, draft: &mut AppSettings) {
    ui.label(RichText::new(&strings.graphics).heading());
    ui.add_space(8.0);
    ui.label(&strings.quality);
    for quality in GraphicsQuality::all() {
        let label = match quality {
            GraphicsQuality::Standard => &strings.quality_standard,
            GraphicsQuality::High => &strings.quality_high,
        };
        ui.radio_value(&mut draft.graphics_quality, quality, label);
    }
    let mut render_scale = draft.render_scale.get();
    if ui
        .add(
            egui::Slider::new(&mut render_scale, RenderScale::MIN..=RenderScale::MAX)
                .text(&strings.render_scale)
                .fixed_decimals(2),
        )
        .changed()
    {
        draft.render_scale = RenderScale::new(render_scale);
    }
    ui.add_space(6.0);
    ui.label(&strings.render_distance);
    ui.horizontal(|ui| {
        for distance in RenderDistance::all() {
            ui.selectable_value(&mut draft.render_distance, distance, distance.label());
        }
    });
    let spawn_area = draft.render_distance.spawn_area();
    ui.small(format!(
        "{}: {} · {}: {}",
        strings.render_distance_chunks,
        spawn_area.chunk_count(),
        strings.render_distance_reach,
        spawn_area.horizontal_reach_voxels(),
    ));
    ui.add_space(6.0);

    ui.checkbox(&mut draft.dynamic_resolution, &strings.dynamic_resolution);
    ui.checkbox(&mut draft.vsync_enabled, &strings.vsync);
    let mut uncapped = draft.fps_cap.is_none();
    ui.checkbox(&mut uncapped, &strings.uncapped);
    let mut fps_cap = draft.fps_cap.unwrap_or(60);
    let changed = ui
        .add_enabled(
            !uncapped,
            egui::Slider::new(&mut fps_cap, 30..=240)
                .text(&strings.fps_cap)
                .suffix(" FPS"),
        )
        .changed();
    if uncapped {
        draft.fps_cap = None;
    } else if changed || draft.fps_cap.is_none() {
        draft.fps_cap = Some(fps_cap);
    }
}

fn draw_audio(ui: &mut egui::Ui, strings: &SettingsStrings, draft: &mut AppSettings) {
    ui.label(RichText::new(&strings.audio).heading());
    ui.add_space(8.0);
    ui.add(egui::Slider::new(&mut draft.audio.master, 0.0..=1.0).text(&strings.master_volume));
    ui.add(egui::Slider::new(&mut draft.audio.music, 0.0..=1.0).text(&strings.music_volume));
    ui.add(egui::Slider::new(&mut draft.audio.effects, 0.0..=1.0).text(&strings.effects_volume));
    ui.add(egui::Slider::new(&mut draft.audio.voice, 0.0..=1.0).text(&strings.voice_volume));
    ui.add(egui::Slider::new(&mut draft.audio.ambient, 0.0..=1.0).text(&strings.ambient_volume));
}

fn draw_controls(
    ui: &mut egui::Ui,
    strings: &SettingsStrings,
    app: &CosmosApp,
    draft: &mut AppSettings,
    awaiting_binding: &mut Option<PendingBinding>,
) {
    ui.label(RichText::new(&strings.controls).heading());
    ui.add_space(8.0);
    ui.add(
        egui::Slider::new(&mut draft.look.mouse_sensitivity, 0.1..=4.0)
            .text(&strings.mouse_sensitivity),
    );
    ui.checkbox(&mut draft.look.invert_y, &strings.invert_y);
    ui.add_space(8.0);
    for action in BindingAction::all() {
        let action_label = match action {
            BindingAction::MoveForward => &strings.move_forward,
            BindingAction::MoveBackward => &strings.move_backward,
            BindingAction::MoveLeft => &strings.move_left,
            BindingAction::MoveRight => &strings.move_right,
            BindingAction::OpenChat => &strings.open_chat,
            BindingAction::ToggleScriptEditor => &strings.toggle_script_editor,
        };
        ui.horizontal(|ui| {
            ui.label(action_label);
            let button_label = if *awaiting_binding == Some(PendingBinding::Keyboard(action)) {
                strings.press_key.clone()
            } else {
                app.settings.controls.binding(action).label()
            };
            if ui.button(button_label).clicked() {
                *awaiting_binding = Some(PendingBinding::Keyboard(action));
            }
        });
    }
    ui.add_space(12.0);
    ui.label(RichText::new(&strings.gamepad).heading());
    for action in GamepadBindingAction::all() {
        let action_label = match action {
            GamepadBindingAction::OpenChat => &strings.open_chat,
            GamepadBindingAction::ToggleScriptEditor => &strings.toggle_script_editor,
            GamepadBindingAction::InteractTarget => &strings.interact_target,
            GamepadBindingAction::BreakTarget => &strings.break_target,
            GamepadBindingAction::QuickbarPrevious => &strings.quickbar_previous,
            GamepadBindingAction::QuickbarNext => &strings.quickbar_next,
        };
        ui.horizontal(|ui| {
            ui.label(action_label);
            let button_label = if *awaiting_binding == Some(PendingBinding::Gamepad(action)) {
                strings.press_button.clone()
            } else {
                app.settings.gamepad.binding(action).label().to_owned()
            };
            if ui.button(button_label).clicked() {
                *awaiting_binding = Some(PendingBinding::Gamepad(action));
            }
        });
    }
}

fn draw_gameplay(ui: &mut egui::Ui, strings: &SettingsStrings, draft: &mut AppSettings) {
    ui.label(RichText::new(&strings.gameplay).heading());
    ui.add_space(8.0);
    ui.checkbox(&mut draft.gameplay.hints_enabled, &strings.hints_enabled);
    ui.checkbox(
        &mut draft.gameplay.coordinates_visible,
        &strings.coordinates_visible,
    );
    ui.add(
        egui::Slider::new(
            &mut draft.gameplay.camera_fov_degrees,
            MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES,
        )
        .text(&strings.camera_fov)
        .suffix("°")
        .fixed_decimals(0),
    );
    ui.label(&strings.crosshair_style);
    for style in CrosshairStyle::all() {
        let label = match style {
            CrosshairStyle::Plus => &strings.crosshair_plus,
            CrosshairStyle::Dot => &strings.crosshair_dot,
            CrosshairStyle::Ring => &strings.crosshair_ring,
        };
        ui.radio_value(&mut draft.gameplay.crosshair_style, style, label);
    }
}

fn draw_accessibility(ui: &mut egui::Ui, strings: &SettingsStrings, draft: &mut AppSettings) {
    ui.label(RichText::new(&strings.accessibility).heading());
    ui.add_space(8.0);
    ui.add(
        egui::Slider::new(&mut draft.accessibility.ui_scale, 0.75..=1.75).text(&strings.ui_scale),
    );
}
