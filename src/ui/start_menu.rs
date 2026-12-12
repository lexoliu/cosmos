use egui::{Color32, TextureHandle};

use crate::app::{AppScreen, CosmosApp};
use crate::game_mode::GameMode;
use crate::i18n::Localizer;
use crate::menu_view::{StartMenuItemViewModel, StartMenuViewModel};
use crate::ui::visuals::menu_backdrop_frame;

/// Width of the game-mode selector, in points. Needed as a number because the
/// selector has to be centred by hand; see the comment at its call site.
const MODE_SELECTOR_WIDTH: f32 = 300.0;

pub fn draw_start_menu(
    ctx: &egui::Context,
    app: &mut CosmosApp,
    localizer: &Localizer,
    save_thumbnail: Option<&TextureHandle>,
) {
    let mut activate = None;
    let mut load_selected = false;
    let mut export_selected = false;
    let mut import_save = false;
    let mut rename_selected = false;
    let mut delete_selected = false;

    {
        let menu = match &mut app.screen {
            AppScreen::StartMenu(menu) => menu,
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => panic!("start menu UI rendered outside start menu screen"),
        };
        let model = StartMenuViewModel::from_state(menu, localizer);
        let mut selected_mode = model.selected_mode;

        egui::CentralPanel::default()
            .frame(menu_backdrop_frame())
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(48.0);
                    ui.heading(&model.title);
                    ui.add_space(16.0);
                    // One control rather than a row of radios.
                    //
                    // `vertical_centered` centres a child by its own width, and a
                    // `horizontal` group claims the panel's full width — so the row
                    // of four radios laid itself out from the left edge of the
                    // window and ran off it. A combo box is a single widget, so it
                    // centres correctly at any window size, and it shows the
                    // current mode itself, which the separate label duplicated.
                    // `vertical_centered` centres a child by the width it
                    // allocates, and both a `horizontal` row of radios and a combo
                    // box allocate everything they are offered — so either one
                    // pins itself to the left edge of the window. Giving the combo
                    // an explicit width makes the surrounding row able to centre
                    // it by hand.
                    ui.horizontal(|ui| {
                        ui.add_space(((ui.available_width() - MODE_SELECTOR_WIDTH) * 0.5).max(0.0));
                        egui::ComboBox::from_id_salt("game-mode")
                            .width(MODE_SELECTOR_WIDTH)
                            .selected_text(format!(
                                "{}: {}",
                                model.game_mode_label, model.selected_mode_label
                            ))
                            .show_ui(ui, |ui| {
                                for mode in GameMode::ALL {
                                    if ui
                                        .selectable_value(
                                            &mut selected_mode,
                                            mode,
                                            mode.label(&localizer.strings().game_mode),
                                        )
                                        .clicked()
                                    {
                                        menu.select_mode(mode);
                                    }
                                }
                            });
                    });
                    ui.add_space(8.0);
                    if let Some(continue_hint) = &model.continue_hint {
                        ui.small(continue_hint);
                    }
                    ui.add_space(12.0);
                    for StartMenuItemViewModel {
                        action,
                        label,
                        enabled,
                    } in &model.items
                    {
                        let response = ui.add_enabled(
                            *enabled,
                            egui::Button::new(label).selected(*action == model.selected),
                        );
                        if response.clicked() {
                            activate = Some(*action);
                        }
                    }

                    match model.selected {
                        crate::menu::StartMenuAction::HostGame => {
                            ui.add_space(16.0);
                            ui.separator();
                            ui.add_space(12.0);
                            ui.label(&model.player_name_label);
                            ui.text_edit_singleline(menu.player_name_buffer_mut());
                            ui.label(&model.host_port_label);
                            ui.text_edit_singleline(menu.host_port_buffer_mut());
                            if ui.button(&model.start_host_label).clicked() {
                                activate = Some(crate::menu::StartMenuAction::HostGame);
                            }
                        }
                        crate::menu::StartMenuAction::JoinServer => {
                            ui.add_space(16.0);
                            ui.separator();
                            ui.add_space(12.0);
                            ui.label(&model.player_name_label);
                            ui.text_edit_singleline(menu.player_name_buffer_mut());
                            ui.label(&model.server_address_label);
                            ui.text_edit_singleline(menu.server_addr_buffer_mut());
                            if ui.button(&model.connect_server_label).clicked() {
                                activate = Some(crate::menu::StartMenuAction::JoinServer);
                            }
                        }
                        _ => {}
                    }

                    if let Some(network_error) = &model.network_error {
                        ui.add_space(12.0);
                        ui.colored_label(
                            Color32::from_rgb(255, 120, 120),
                            format!("{}: {}", model.network_error_label, network_error),
                        );
                    }

                    if model.save_browser_open {
                        ui.add_space(24.0);
                        ui.separator();
                        ui.add_space(12.0);
                        ui.heading(&model.saves_title);
                        if model.save_slots.is_empty() {
                            ui.small(&model.no_saves_label);
                            ui.add_space(8.0);
                            if ui.button(&model.import_save_label).clicked() {
                                import_save = true;
                            }
                        } else {
                            ui.columns(2, |columns| {
                                columns[0].vertical(|ui| {
                                    for slot in &model.save_slots {
                                        if ui.selectable_label(slot.selected, &slot.name).clicked()
                                        {
                                            menu.select_save(slot.index);
                                        }
                                    }
                                });
                                columns[1].vertical(|ui| {
                                    let selected = model
                                    .selected_save
                                    .and_then(|index| {
                                        model.save_slots.iter().find(|slot| slot.index == index)
                                    })
                                    .unwrap_or_else(|| {
                                        panic!(
                                            "save browser open without a selected save view model"
                                        )
                                    });
                                    ui.label(format!(
                                        "{}: {}",
                                        model.save_name_label, selected.name
                                    ));
                                    ui.label(format!(
                                        "{}: {}",
                                        model.game_mode_label, selected.game_mode_label
                                    ));
                                    ui.label(format!(
                                        "{}: {}",
                                        model.last_played_label, selected.last_played
                                    ));
                                    ui.label(format!(
                                        "{}: {}",
                                        model.play_time_label, selected.play_time
                                    ));
                                    if let Some(save_thumbnail) = save_thumbnail {
                                        ui.add(
                                            egui::Image::new(save_thumbnail)
                                                .fit_to_exact_size(egui::vec2(256.0, 144.0)),
                                        );
                                    } else {
                                        ui.small(&model.thumbnail_unavailable_label);
                                    }
                                    ui.add_space(8.0);
                                    ui.text_edit_singleline(menu.rename_buffer_mut());
                                    ui.horizontal(|ui| {
                                        if ui.button(&model.load_save_label).clicked() {
                                            load_selected = true;
                                        }
                                        if ui.button(&model.export_save_label).clicked() {
                                            export_selected = true;
                                        }
                                        if ui.button(&model.import_save_label).clicked() {
                                            import_save = true;
                                        }
                                        if ui.button(&model.rename_save_label).clicked() {
                                            rename_selected = true;
                                        }
                                        if ui.button(&model.delete_save_label).clicked() {
                                            delete_selected = true;
                                        }
                                    });
                                });
                            });
                        }
                    }
                });
            });
        if selected_mode != model.selected_mode {
            menu.select_mode(selected_mode);
        }
        if let Some(action) = activate {
            menu.select(action);
        }
    }

    if rename_selected {
        app.rename_selected_save();
    }
    if delete_selected {
        app.delete_selected_save();
    }
    if export_selected {
        app.export_selected_save();
    }
    if import_save {
        app.import_save_archive();
    }
    if load_selected {
        app.load_selected_save();
    } else if activate.is_some() {
        app.activate_menu_selection();
    }
}
