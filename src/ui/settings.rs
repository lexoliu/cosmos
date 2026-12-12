use egui::{Color32, RichText};

use crate::app::{AppScreen, CosmosApp};
use crate::i18n::{Language, Localizer};
use crate::settings::{
    AppSettings, BindingAction, ColorblindMode, CrosshairStyle, GamepadBindingAction,
    GraphicsQuality, InputBindings, PendingBinding, RenderDistance, SettingsCategory,
};
use crate::ui::visuals::{accent_color, menu_backdrop_frame};
use cosmos_render::{MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES, RenderScale};

/// Renders the categorized Settings screen (Language, Identity, Graphics,
/// Audio, Controls, Gameplay, Accessibility).
pub fn draw_settings(ctx: &egui::Context, app: &mut CosmosApp, localizer: &Localizer) {
    let mut draft = app.settings.clone();
    let mut go_back = false;
    let (
        mut awaiting_binding,
        mut friend_code_buffer,
        mut friend_status,
        mut mnemonic_display,
        mut mnemonic_input_buffer,
        mut identity_status,
        mut selected_category,
    ) = match &app.screen {
        AppScreen::Settings(state) => (
            state.awaiting_binding,
            state.friend_code_buffer.clone(),
            state.friend_status.clone(),
            state.mnemonic_display.clone(),
            state.mnemonic_input_buffer.clone(),
            state.identity_status.clone(),
            state.category,
        ),
        AppScreen::StartMenu(_)
        | AppScreen::Loading(_)
        | AppScreen::RemoteLoading(_)
        | AppScreen::InGame(_)
        | AppScreen::Exiting => panic!("settings UI rendered outside settings screen"),
    };

    let mut category_action = CategoryAction::default();

    egui::CentralPanel::default()
        .frame(menu_backdrop_frame())
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(36.0);
                ui.heading(RichText::new(localizer.get("settings.title")).color(accent_color()));
                ui.add_space(12.0);

                draw_category_tabs(ui, localizer, &mut selected_category);

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(8.0);

                egui::ScrollArea::vertical()
                    .auto_shrink([false, true])
                    .max_height(ui.available_height() - 60.0)
                    .show(ui, |ui| {
                        ui.set_max_width(600.0);
                        match selected_category {
                            SettingsCategory::Language => {
                                draw_language(ui, localizer, &mut draft);
                            }
                            SettingsCategory::Identity => {
                                draw_identity(
                                    ui,
                                    localizer,
                                    app,
                                    &mut friend_code_buffer,
                                    &friend_status,
                                    &mnemonic_display,
                                    &mut mnemonic_input_buffer,
                                    &identity_status,
                                    &mut category_action,
                                );
                            }
                            SettingsCategory::Graphics => {
                                draw_graphics(ui, localizer, &mut draft, &mut category_action);
                            }
                            SettingsCategory::Audio => {
                                draw_audio(ui, localizer, &mut draft);
                            }
                            SettingsCategory::Controls => {
                                draw_controls(
                                    ui,
                                    localizer,
                                    app,
                                    &mut draft,
                                    &mut awaiting_binding,
                                    &mut category_action,
                                );
                            }
                            SettingsCategory::Gameplay => {
                                draw_gameplay(ui, localizer, &mut draft);
                            }
                            SettingsCategory::Accessibility => {
                                draw_accessibility(ui, localizer, &mut draft);
                            }
                        }
                    });

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);
                if ui.button(localizer.get("settings.back")).clicked() {
                    go_back = true;
                }
            });
        });

    if category_action.reset_bindings {
        draft.controls = InputBindings::default();
        awaiting_binding = None;
    }

    if draft != app.settings {
        app.apply_settings(draft);
    }

    if category_action.request_reference_screenshot {
        app.request_reference_screenshot();
    }

    if category_action.export_mnemonic {
        mnemonic_display = Some(app.export_identity_mnemonic());
        identity_status = Some(localizer.get("settings.mnemonic_exported").to_owned());
    }
    if category_action.clear_mnemonic {
        mnemonic_display = None;
    }
    if category_action.import_mnemonic {
        match app.import_identity_mnemonic(&mnemonic_input_buffer) {
            Ok(backup_path) => {
                mnemonic_input_buffer.clear();
                mnemonic_display = None;
                let mut status = localizer.get("settings.mnemonic_imported").to_owned();
                if let Some(path) = backup_path {
                    status.push_str(" — ");
                    status.push_str(&localizer.format(
                        "settings.backup_created",
                        &[("path", &path.display().to_string())],
                    ));
                }
                identity_status = Some(status);
            }
            Err(_) => {
                identity_status = Some(localizer.get("settings.mnemonic_invalid").to_owned());
            }
        }
    }
    if category_action.export_keyfile
        && let Some(path) = rfd::FileDialog::new()
            .add_filter("Cosmos Identity Key", &["key"])
            .set_file_name("identity.key")
            .save_file()
    {
        identity_status = Some(match app.export_identity_keyfile(&path) {
            Ok(()) => localizer.get("settings.keyfile_exported").to_owned(),
            Err(_) => localizer.get("settings.keyfile_invalid").to_owned(),
        });
    }
    if category_action.import_keyfile
        && let Some(path) = rfd::FileDialog::new()
            .add_filter("Cosmos Identity Key", &["key"])
            .pick_file()
    {
        identity_status = Some(match app.import_identity_keyfile(&path) {
            Ok(backup_path) => {
                let mut status = localizer.get("settings.keyfile_imported").to_owned();
                if let Some(backup) = backup_path {
                    status.push_str(" — ");
                    status.push_str(&localizer.format(
                        "settings.backup_created",
                        &[("path", &backup.display().to_string())],
                    ));
                }
                status
            }
            Err(_) => localizer.get("settings.keyfile_invalid").to_owned(),
        });
    }

    if category_action.add_friend
        || category_action.remove_friend
        || category_action.remove_friend_code.is_some()
    {
        let result = if category_action.add_friend {
            app.add_friend_code(&friend_code_buffer)
        } else {
            app.remove_friend_code(
                category_action
                    .remove_friend_code
                    .as_deref()
                    .unwrap_or(friend_code_buffer.as_str()),
            )
        };
        friend_status = Some(match result {
            Ok(()) if category_action.add_friend => {
                localizer.get("settings.friend_added").to_owned()
            }
            Ok(()) => localizer.get("settings.friend_removed").to_owned(),
            Err(error) if error == "friend-already-added" => {
                localizer.get("settings.friend_already_added").to_owned()
            }
            Err(error) if error == "friend-missing" => {
                localizer.get("settings.friend_missing").to_owned()
            }
            Err(_) => localizer.get("settings.friend_invalid").to_owned(),
        });
    }
    if let AppScreen::Settings(state) = &mut app.screen {
        state.awaiting_binding = awaiting_binding;
        state.friend_code_buffer = friend_code_buffer;
        state.friend_status = friend_status;
        state.mnemonic_display = mnemonic_display;
        state.mnemonic_input_buffer = mnemonic_input_buffer;
        state.identity_status = identity_status;
        state.category = selected_category;
    }
    if go_back {
        app.return_from_settings();
    }
}

#[derive(Default)]
struct CategoryAction {
    add_friend: bool,
    remove_friend: bool,
    remove_friend_code: Option<String>,
    export_mnemonic: bool,
    clear_mnemonic: bool,
    import_mnemonic: bool,
    export_keyfile: bool,
    import_keyfile: bool,
    reset_bindings: bool,
    request_reference_screenshot: bool,
}

fn category_label<'a>(localizer: &'a Localizer, category: SettingsCategory) -> &'a str {
    let key = match category {
        SettingsCategory::Language => "settings.language",
        SettingsCategory::Identity => "settings.identity",
        SettingsCategory::Graphics => "settings.graphics",
        SettingsCategory::Audio => "settings.audio",
        SettingsCategory::Controls => "settings.controls",
        SettingsCategory::Gameplay => "settings.gameplay",
        SettingsCategory::Accessibility => "settings.accessibility",
    };
    localizer.get(key)
}

fn draw_category_tabs(ui: &mut egui::Ui, localizer: &Localizer, selected: &mut SettingsCategory) {
    ui.horizontal_wrapped(|ui| {
        for category in SettingsCategory::ALL {
            let is_selected = *selected == category;
            let label = RichText::new(category_label(localizer, category)).strong();
            if ui.selectable_label(is_selected, label).clicked() {
                *selected = category;
            }
        }
    });
}

fn draw_language(ui: &mut egui::Ui, localizer: &Localizer, draft: &mut AppSettings) {
    ui.label(RichText::new(localizer.get("settings.language")).heading());
    ui.add_space(8.0);
    for language in Language::all() {
        ui.radio_value(
            &mut draft.language,
            language,
            localizer.language_label(language),
        );
    }
}

#[expect(clippy::too_many_arguments)]
fn draw_identity(
    ui: &mut egui::Ui,
    localizer: &Localizer,
    app: &CosmosApp,
    friend_code_buffer: &mut String,
    friend_status: &Option<String>,
    mnemonic_display: &Option<String>,
    mnemonic_input_buffer: &mut String,
    identity_status: &Option<String>,
    action: &mut CategoryAction,
) {
    ui.label(RichText::new(localizer.get("settings.identity")).heading());
    ui.monospace(format!(
        "{}: {}",
        localizer.get("settings.identity_code"),
        app.identity_code_text()
    ));
    ui.add_space(8.0);

    ui.horizontal_wrapped(|ui| {
        if ui
            .button(localizer.get("settings.export_mnemonic"))
            .clicked()
        {
            action.export_mnemonic = true;
        }
        if ui
            .button(localizer.get("settings.export_keyfile"))
            .clicked()
        {
            action.export_keyfile = true;
        }
        if ui
            .button(localizer.get("settings.import_keyfile"))
            .clicked()
        {
            action.import_keyfile = true;
        }
    });

    if let Some(phrase) = mnemonic_display {
        ui.add_space(6.0);
        ui.label(RichText::new(localizer.get("settings.mnemonic_phrase")).strong());
        ui.colored_label(
            Color32::from_rgb(255, 196, 96),
            localizer.get("settings.mnemonic_warning"),
        );
        ui.group(|ui| {
            ui.monospace(phrase);
        });
        if ui
            .small_button(localizer.get("script_editor.close"))
            .clicked()
        {
            action.clear_mnemonic = true;
        }
    }

    ui.add_space(8.0);
    ui.label(localizer.get("settings.mnemonic_input"));
    ui.add(
        egui::TextEdit::multiline(mnemonic_input_buffer)
            .desired_rows(2)
            .desired_width(520.0),
    );
    if ui
        .add_enabled(
            !mnemonic_input_buffer.trim().is_empty(),
            egui::Button::new(localizer.get("settings.import_mnemonic")),
        )
        .clicked()
    {
        action.import_mnemonic = true;
    }

    if let Some(status) = identity_status {
        ui.add_space(4.0);
        ui.small(status);
    }

    ui.add_space(12.0);
    ui.separator();
    ui.add_space(8.0);

    ui.label(RichText::new(localizer.get("settings.friends")).heading());
    ui.label(format!(
        "{}: {}",
        localizer.get("settings.friend_count"),
        app.friend_count()
    ));
    ui.horizontal(|ui| {
        ui.label(localizer.get("settings.friend_code"));
        ui.add(egui::TextEdit::singleline(friend_code_buffer).desired_width(300.0));
    });
    ui.horizontal(|ui| {
        if ui.button(localizer.get("settings.add_friend")).clicked() {
            action.add_friend = true;
        }
        if ui.button(localizer.get("settings.remove_friend")).clicked() {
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
                        if ui
                            .small_button(localizer.get("settings.remove_friend"))
                            .clicked()
                        {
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

fn draw_graphics(
    ui: &mut egui::Ui,
    localizer: &Localizer,
    draft: &mut AppSettings,
    action: &mut CategoryAction,
) {
    ui.label(RichText::new(localizer.get("settings.graphics")).heading());
    ui.add_space(8.0);
    ui.label(localizer.get("settings.quality"));
    for quality in GraphicsQuality::all() {
        let label = match quality {
            GraphicsQuality::Standard => localizer.get("settings.quality_standard"),
            GraphicsQuality::High => localizer.get("settings.quality_high"),
        };
        ui.radio_value(&mut draft.graphics_quality, quality, label);
    }
    let mut render_scale = draft.render_scale.get();
    if ui
        .add(
            egui::Slider::new(&mut render_scale, RenderScale::MIN..=RenderScale::MAX)
                .text(localizer.get("settings.render_scale"))
                .fixed_decimals(2),
        )
        .changed()
    {
        draft.render_scale = RenderScale::new(render_scale);
    }
    ui.add_space(6.0);
    ui.label(localizer.get("settings.render_distance"));
    ui.horizontal(|ui| {
        for distance in RenderDistance::all() {
            ui.selectable_value(
                &mut draft.render_distance,
                distance,
                localizer.get(distance.label_key()),
            );
        }
    });
    let spawn_area = draft.render_distance.spawn_area();
    ui.small(format!(
        "{}: {} · {}: {}",
        localizer.get("settings.render_distance_chunks"),
        spawn_area.chunk_count(),
        localizer.get("settings.render_distance_reach"),
        spawn_area.horizontal_reach_voxels(),
    ));
    ui.add_space(6.0);

    ui.checkbox(
        &mut draft.dynamic_resolution,
        localizer.get("settings.dynamic_resolution"),
    );
    ui.checkbox(
        &mut draft.hdr_enabled,
        localizer.get("settings.hdr_enabled"),
    );
    ui.checkbox(&mut draft.vsync_enabled, localizer.get("settings.vsync"));
    let mut uncapped = draft.fps_cap.is_none();
    ui.checkbox(&mut uncapped, localizer.get("settings.uncapped"));
    let mut fps_cap = draft.fps_cap.unwrap_or(60);
    let changed = ui
        .add_enabled(
            !uncapped,
            egui::Slider::new(&mut fps_cap, 30..=240)
                .text(localizer.get("settings.fps_cap"))
                .suffix(" FPS"),
        )
        .changed();
    if uncapped {
        draft.fps_cap = None;
    } else if changed || draft.fps_cap.is_none() {
        draft.fps_cap = Some(fps_cap);
    }

    ui.add_space(8.0);
    if ui
        .button(localizer.get("settings.screenshot_reference"))
        .clicked()
    {
        action.request_reference_screenshot = true;
    }
}

fn draw_audio(ui: &mut egui::Ui, localizer: &Localizer, draft: &mut AppSettings) {
    ui.label(RichText::new(localizer.get("settings.audio")).heading());
    ui.add_space(8.0);
    ui.add(
        egui::Slider::new(&mut draft.audio.master, 0.0..=1.0)
            .text(localizer.get("settings.master_volume")),
    );
    ui.add(
        egui::Slider::new(&mut draft.audio.music, 0.0..=1.0)
            .text(localizer.get("settings.music_volume")),
    );
    ui.add(
        egui::Slider::new(&mut draft.audio.effects, 0.0..=1.0)
            .text(localizer.get("settings.effects_volume")),
    );
    ui.add(
        egui::Slider::new(&mut draft.audio.voice, 0.0..=1.0)
            .text(localizer.get("settings.voice_volume")),
    );
    ui.add(
        egui::Slider::new(&mut draft.audio.ambient, 0.0..=1.0)
            .text(localizer.get("settings.ambient_volume")),
    );
}

fn draw_controls(
    ui: &mut egui::Ui,
    localizer: &Localizer,
    app: &CosmosApp,
    draft: &mut AppSettings,
    awaiting_binding: &mut Option<PendingBinding>,
    action: &mut CategoryAction,
) {
    ui.label(RichText::new(localizer.get("settings.controls")).heading());
    ui.add_space(8.0);
    ui.add(
        egui::Slider::new(&mut draft.look.mouse_sensitivity, 0.1..=4.0)
            .text(localizer.get("settings.mouse_sensitivity")),
    );
    ui.checkbox(&mut draft.look.invert_y, localizer.get("settings.invert_y"));
    ui.add_space(8.0);
    for binding_action in BindingAction::all() {
        ui.horizontal(|ui| {
            ui.label(localizer.get(binding_action.label_key()));
            let button_label =
                if *awaiting_binding == Some(PendingBinding::Keyboard(binding_action)) {
                    localizer.get("settings.press_key_or_button").to_owned()
                } else {
                    app.settings
                        .controls
                        .binding(binding_action)
                        .localized_label(localizer)
                };
            if ui.button(button_label).clicked() {
                *awaiting_binding = Some(PendingBinding::Keyboard(binding_action));
            }
        });
    }
    ui.add_space(6.0);
    if ui
        .button(localizer.get("settings.reset_bindings"))
        .clicked()
    {
        action.reset_bindings = true;
    }

    ui.add_space(12.0);
    ui.label(RichText::new(localizer.get("settings.gamepad")).heading());
    for gp_action in GamepadBindingAction::all() {
        ui.horizontal(|ui| {
            ui.label(localizer.get(gp_action.label_key()));
            let button_label = if *awaiting_binding == Some(PendingBinding::Gamepad(gp_action)) {
                localizer.get("settings.press_button").to_owned()
            } else {
                app.settings.gamepad.binding(gp_action).label().to_owned()
            };
            if ui.button(button_label).clicked() {
                *awaiting_binding = Some(PendingBinding::Gamepad(gp_action));
            }
        });
    }
}

fn draw_gameplay(ui: &mut egui::Ui, localizer: &Localizer, draft: &mut AppSettings) {
    ui.label(RichText::new(localizer.get("settings.gameplay")).heading());
    ui.add_space(8.0);
    ui.checkbox(
        &mut draft.gameplay.hints_enabled,
        localizer.get("settings.hints_enabled"),
    );
    ui.checkbox(
        &mut draft.gameplay.coordinates_visible,
        localizer.get("settings.coordinates_visible"),
    );
    ui.add(
        egui::Slider::new(
            &mut draft.gameplay.camera_fov_degrees,
            MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES,
        )
        .text(localizer.get("settings.camera_fov"))
        .suffix("°")
        .fixed_decimals(0),
    );
    ui.label(localizer.get("settings.crosshair_style"));
    for style in CrosshairStyle::all() {
        let label = match style {
            CrosshairStyle::Plus => localizer.get("settings.crosshair_plus"),
            CrosshairStyle::Dot => localizer.get("settings.crosshair_dot"),
            CrosshairStyle::Ring => localizer.get("settings.crosshair_ring"),
        };
        ui.radio_value(&mut draft.gameplay.crosshair_style, style, label);
    }
}

fn draw_accessibility(ui: &mut egui::Ui, localizer: &Localizer, draft: &mut AppSettings) {
    ui.label(RichText::new(localizer.get("settings.accessibility")).heading());
    ui.add_space(8.0);
    ui.add(
        egui::Slider::new(&mut draft.accessibility.ui_scale, 0.75..=1.75)
            .text(localizer.get("settings.ui_scale")),
    );
    ui.add(
        egui::Slider::new(&mut draft.accessibility.subtitle_size, 0.75..=2.0)
            .text(localizer.get("settings.subtitle_size")),
    );
    ui.add_space(6.0);
    ui.label(localizer.get("settings.colorblind_mode"));
    for mode in ColorblindMode::ALL {
        ui.radio_value(
            &mut draft.accessibility.colorblind_mode,
            mode,
            localizer.get(mode.label_key()),
        );
    }
}
