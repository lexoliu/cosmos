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
    let mut panel = match &app.screen {
        AppScreen::Settings(state) => SettingsPanelState {
            awaiting_binding: state.awaiting_binding,
            friend_code_buffer: state.friend_code_buffer.clone(),
            friend_status: state.friend_status.clone(),
            mnemonic_display: state.mnemonic_display.clone(),
            mnemonic_input_buffer: state.mnemonic_input_buffer.clone(),
            identity_status: state.identity_status.clone(),
            category: state.category,
        },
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

                draw_category_tabs(ui, localizer, &mut panel.category);

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(8.0);

                egui::ScrollArea::vertical()
                    .auto_shrink([false, true])
                    .max_height(ui.available_height() - 60.0)
                    .show(ui, |ui| {
                        ui.set_max_width(600.0);
                        draw_selected_category(
                            ui,
                            localizer,
                            app,
                            &mut draft,
                            &mut panel,
                            &mut category_action,
                        );
                    });

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);
                if ui.button(localizer.get("settings.back")).clicked() {
                    go_back = true;
                }
            });
        });

    apply_settings_actions(app, localizer, draft, &mut panel, &category_action);
    if let AppScreen::Settings(state) = &mut app.screen {
        state.awaiting_binding = panel.awaiting_binding;
        state.friend_code_buffer = panel.friend_code_buffer;
        state.friend_status = panel.friend_status;
        state.mnemonic_display = panel.mnemonic_display;
        state.mnemonic_input_buffer = panel.mnemonic_input_buffer;
        state.identity_status = panel.identity_status;
        state.category = panel.category;
    }
    if go_back {
        app.return_from_settings();
    }
}

struct SettingsPanelState {
    awaiting_binding: Option<PendingBinding>,
    friend_code_buffer: String,
    friend_status: Option<String>,
    mnemonic_display: Option<String>,
    mnemonic_input_buffer: String,
    identity_status: Option<String>,
    category: SettingsCategory,
}

#[derive(Clone, Copy)]
enum IdentityAction {
    ExportMnemonic,
    ClearMnemonic,
    ImportMnemonic,
    ExportKeyfile,
    ImportKeyfile,
}

enum FriendAction {
    Add,
    RemoveTyped,
    RemoveCode(String),
}

#[derive(Default)]
struct CategoryAction {
    identity: Option<IdentityAction>,
    friend: Option<FriendAction>,
    reset_bindings: bool,
    request_reference_screenshot: bool,
}

fn draw_selected_category(
    ui: &mut egui::Ui,
    localizer: &Localizer,
    app: &CosmosApp,
    draft: &mut AppSettings,
    panel: &mut SettingsPanelState,
    category_action: &mut CategoryAction,
) {
    match panel.category {
        SettingsCategory::Language => draw_language(ui, localizer, draft),
        SettingsCategory::Identity => draw_identity(ui, localizer, app, panel, category_action),
        SettingsCategory::Graphics => draw_graphics(ui, localizer, draft, category_action),
        SettingsCategory::Audio => draw_audio(ui, localizer, draft),
        SettingsCategory::Controls => draw_controls(
            ui,
            localizer,
            app,
            draft,
            &mut panel.awaiting_binding,
            category_action,
        ),
        SettingsCategory::Gameplay => draw_gameplay(ui, localizer, draft),
        SettingsCategory::Accessibility => draw_accessibility(ui, localizer, draft),
    }
}

fn apply_settings_actions(
    app: &mut CosmosApp,
    localizer: &Localizer,
    mut draft: AppSettings,
    panel: &mut SettingsPanelState,
    category_action: &CategoryAction,
) {
    if category_action.reset_bindings {
        draft.controls = InputBindings::default();
        panel.awaiting_binding = None;
    }
    if draft != app.settings {
        app.apply_settings(draft);
    }
    if category_action.request_reference_screenshot {
        app.request_reference_screenshot();
    }
    if let Some(identity_action) = category_action.identity {
        apply_identity_action(app, localizer, panel, identity_action);
    }
    if let Some(friend_action) = &category_action.friend {
        apply_friend_action(app, localizer, panel, friend_action);
    }
}

fn format_backup_status(
    localizer: &Localizer,
    key: &str,
    backup_path: Option<&std::path::Path>,
) -> String {
    let mut status = localizer.get(key).to_owned();
    if let Some(path) = backup_path {
        status.push_str(" — ");
        status.push_str(&localizer.format(
            "settings.backup_created",
            &[("path", &path.display().to_string())],
        ));
    }
    status
}

fn apply_identity_action(
    app: &mut CosmosApp,
    localizer: &Localizer,
    panel: &mut SettingsPanelState,
    action: IdentityAction,
) {
    match action {
        IdentityAction::ExportMnemonic => {
            panel.mnemonic_display = Some(app.export_identity_mnemonic());
            panel.identity_status = Some(localizer.get("settings.mnemonic_exported").to_owned());
        }
        IdentityAction::ClearMnemonic => {
            panel.mnemonic_display = None;
        }
        IdentityAction::ImportMnemonic => {
            panel.identity_status = Some(
                match app.import_identity_mnemonic(&panel.mnemonic_input_buffer) {
                    Ok(backup_path) => {
                        panel.mnemonic_input_buffer.clear();
                        panel.mnemonic_display = None;
                        format_backup_status(
                            localizer,
                            "settings.mnemonic_imported",
                            backup_path.as_deref(),
                        )
                    }
                    Err(_) => localizer.get("settings.mnemonic_invalid").to_owned(),
                },
            );
        }
        IdentityAction::ExportKeyfile => {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Cosmos Identity Key", &["key"])
                .set_file_name("identity.key")
                .save_file()
            {
                panel.identity_status = Some(match app.export_identity_keyfile(&path) {
                    Ok(()) => localizer.get("settings.keyfile_exported").to_owned(),
                    Err(_) => localizer.get("settings.keyfile_invalid").to_owned(),
                });
            }
        }
        IdentityAction::ImportKeyfile => {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Cosmos Identity Key", &["key"])
                .pick_file()
            {
                panel.identity_status = Some(app.import_identity_keyfile(&path).map_or_else(
                    |_| localizer.get("settings.keyfile_invalid").to_owned(),
                    |backup_path| {
                        format_backup_status(
                            localizer,
                            "settings.keyfile_imported",
                            backup_path.as_deref(),
                        )
                    },
                ));
            }
        }
    }
}

fn apply_friend_action(
    app: &mut CosmosApp,
    localizer: &Localizer,
    panel: &mut SettingsPanelState,
    action: &FriendAction,
) {
    let is_add = matches!(action, FriendAction::Add);
    let result = match action {
        FriendAction::Add => app.add_friend_code(&panel.friend_code_buffer),
        FriendAction::RemoveTyped => app.remove_friend_code(panel.friend_code_buffer.as_str()),
        FriendAction::RemoveCode(code) => app.remove_friend_code(code.as_str()),
    };
    panel.friend_status = Some(match result {
        Ok(()) if is_add => localizer.get("settings.friend_added").to_owned(),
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

fn category_label(localizer: &Localizer, category: SettingsCategory) -> &str {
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

fn draw_identity(
    ui: &mut egui::Ui,
    localizer: &Localizer,
    app: &CosmosApp,
    panel: &mut SettingsPanelState,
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
            action.identity = Some(IdentityAction::ExportMnemonic);
        }
        if ui
            .button(localizer.get("settings.export_keyfile"))
            .clicked()
        {
            action.identity = Some(IdentityAction::ExportKeyfile);
        }
        if ui
            .button(localizer.get("settings.import_keyfile"))
            .clicked()
        {
            action.identity = Some(IdentityAction::ImportKeyfile);
        }
    });

    if let Some(phrase) = panel.mnemonic_display.as_deref() {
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
            action.identity = Some(IdentityAction::ClearMnemonic);
        }
    }

    ui.add_space(8.0);
    ui.label(localizer.get("settings.mnemonic_input"));
    ui.add(
        egui::TextEdit::multiline(&mut panel.mnemonic_input_buffer)
            .desired_rows(2)
            .desired_width(520.0),
    );
    if ui
        .add_enabled(
            !panel.mnemonic_input_buffer.trim().is_empty(),
            egui::Button::new(localizer.get("settings.import_mnemonic")),
        )
        .clicked()
    {
        action.identity = Some(IdentityAction::ImportMnemonic);
    }

    if let Some(status) = panel.identity_status.as_deref() {
        ui.add_space(4.0);
        ui.small(status);
    }

    ui.add_space(12.0);
    ui.separator();
    ui.add_space(8.0);
    draw_friends_section(ui, localizer, app, panel, action);
}

fn draw_friends_section(
    ui: &mut egui::Ui,
    localizer: &Localizer,
    app: &CosmosApp,
    panel: &mut SettingsPanelState,
    action: &mut CategoryAction,
) {
    ui.label(RichText::new(localizer.get("settings.friends")).heading());
    ui.label(format!(
        "{}: {}",
        localizer.get("settings.friend_count"),
        app.friend_count()
    ));
    ui.horizontal(|ui| {
        ui.label(localizer.get("settings.friend_code"));
        ui.add(egui::TextEdit::singleline(&mut panel.friend_code_buffer).desired_width(300.0));
    });
    ui.horizontal(|ui| {
        if ui.button(localizer.get("settings.add_friend")).clicked() {
            action.friend = Some(FriendAction::Add);
        }
        if ui.button(localizer.get("settings.remove_friend")).clicked() {
            action.friend = Some(FriendAction::RemoveTyped);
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
                            action.friend = Some(FriendAction::RemoveCode(code.clone()));
                        }
                    });
                }
            });
    }
    if let Some(status) = panel.friend_status.as_deref() {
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
