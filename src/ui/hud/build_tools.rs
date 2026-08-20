use egui::{Align2, RichText};

use crate::i18n::Localizer;
use crate::interaction::{BrushShape, BuildBrush, MirrorPlane, SurvivalHudViewModel};
use crate::save;
use crate::ui::visuals::{accent_color, game_panel_frame};

pub fn draw_build_tools(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    hud: &SurvivalHudViewModel,
    localizer: &Localizer,
) {
    let hud_strings = &localizer.strings().hud;
    let system_strings = &localizer.strings().system;
    egui::Window::new("build_tools_panel")
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .default_width(300.0)
        .anchor(Align2::RIGHT_BOTTOM, [-20.0, -20.0])
        .frame(game_panel_frame())
        .show(ctx, |ui| {
            ui.label(
                RichText::new(&hud.build_tools.title)
                    .heading()
                    .color(accent_color()),
            );
            ui.separator();
            let current = session.build_tool_state();
            let mut shape = current.brush.shape;
            let mut primary = current.brush.primary;
            let mut secondary = current.brush.secondary;
            ui.label(format!(
                "{}: {}",
                hud.build_tools.brush_label, hud.build_tools.brush_value
            ));
            ui.horizontal_wrapped(|ui| {
                ui.radio_value(&mut shape, BrushShape::Point, &hud.build_tools.point_label);
                ui.radio_value(&mut shape, BrushShape::Line, &hud.build_tools.line_label);
                ui.radio_value(&mut shape, BrushShape::Plane, &hud.build_tools.plane_label);
                ui.radio_value(&mut shape, BrushShape::Box, &hud.build_tools.box_label);
                ui.radio_value(
                    &mut shape,
                    BrushShape::Sphere,
                    &hud.build_tools.sphere_label,
                );
                ui.radio_value(
                    &mut shape,
                    BrushShape::Cylinder,
                    &hud.build_tools.cylinder_label,
                );
            });
            ui.horizontal(|ui| {
                ui.label(&hud.build_tools.primary_label);
                ui.add(egui::DragValue::new(&mut primary).range(1..=8));
                if matches!(shape, BrushShape::Box | BrushShape::Cylinder) {
                    ui.label(&hud.build_tools.secondary_label);
                    ui.add(egui::DragValue::new(&mut secondary).range(1..=8));
                }
            });
            ui.label(format!(
                "{}: {}",
                hud.build_tools.symmetry_label, hud.build_tools.symmetry_value
            ));
            ui.horizontal(|ui| {
                if ui.button(&hud.build_tools.symmetry_off_label).clicked() {
                    session.set_build_symmetry(None);
                }
                if let Some(target) = session.target() {
                    if ui.button("X").clicked() {
                        session.set_build_symmetry(Some(MirrorPlane::X(target.hit.x)));
                    }
                    if ui.button("Y").clicked() {
                        session.set_build_symmetry(Some(MirrorPlane::Y(target.hit.y)));
                    }
                    if ui.button("Z").clicked() {
                        session.set_build_symmetry(Some(MirrorPlane::Z(target.hit.z)));
                    }
                }
            });
            if shape != current.brush.shape
                || primary != current.brush.primary
                || secondary != current.brush.secondary
            {
                session.set_build_brush(BuildBrush {
                    shape,
                    primary,
                    secondary,
                });
            }
            ui.separator();
            let selection = session.blueprint_selection();
            let selection_value = selection
                .map(|selection| {
                    format!(
                        "{}x{}x{} ({}, {}, {}) -> ({}, {}, {})",
                        selection.size[0],
                        selection.size[1],
                        selection.size[2],
                        selection.start.x,
                        selection.start.y,
                        selection.start.z,
                        selection.end.x,
                        selection.end.y,
                        selection.end.z
                    )
                })
                .unwrap_or_else(|| hud_strings.blueprint_none.clone());
            ui.label(format!(
                "{}: {}",
                hud_strings.blueprint_selection, selection_value
            ));
            let active_blueprint = session.active_blueprint().cloned();
            let active_value = active_blueprint
                .as_ref()
                .map(|blueprint| {
                    format!(
                        "{}x{}x{} / {}",
                        blueprint.size[0],
                        blueprint.size[1],
                        blueprint.size[2],
                        blueprint.voxels.len()
                    )
                })
                .unwrap_or_else(|| hud_strings.blueprint_none.clone());
            ui.label(format!(
                "{}: {}",
                hud_strings.blueprint_active, active_value
            ));
            ui.horizontal(|ui| {
                ui.label(&hud_strings.blueprint_name);
                ui.add(
                    egui::TextEdit::singleline(session.blueprint_name_mut()).desired_width(144.0),
                );
            });
            ui.horizontal_wrapped(|ui| {
                if let Some(target) = session.target() {
                    if ui.button(&hud_strings.blueprint_start).clicked() {
                        session.start_blueprint_selection(target.hit);
                    }
                    if ui.button(&hud_strings.blueprint_end).clicked() {
                        session.finish_blueprint_selection(target.hit);
                    }
                }
                if ui.button(&hud_strings.blueprint_clear).clicked() {
                    session.clear_blueprint_selection();
                }
            });
            let blueprint_name = session.blueprint_name().trim().to_owned();
            let can_capture = selection.is_some_and(|selection| selection.capturable);
            if ui
                .add_enabled(
                    can_capture,
                    egui::Button::new(&hud_strings.blueprint_capture),
                )
                .clicked()
            {
                let _ = session.capture_blueprint_selection();
            }
            ui.horizontal_wrapped(|ui| {
                let has_blueprint = active_blueprint.is_some();
                if ui
                    .add_enabled(
                        has_blueprint && !blueprint_name.is_empty(),
                        egui::Button::new(&hud_strings.blueprint_save),
                    )
                    .clicked()
                {
                    let blueprint = active_blueprint
                        .clone()
                        .expect("save button requires an active blueprint");
                    match save::save_blueprint(&blueprint_name, &blueprint) {
                        Ok(_) => {
                            session.push_system_message(format!(
                                "{} {}",
                                system_strings.blueprint_saved, blueprint_name
                            ));
                        }
                        Err(error) => {
                            session.push_system_message(format!(
                                "{} {}: {error}",
                                system_strings.blueprint_save_failed, blueprint_name
                            ));
                        }
                    }
                }
                if ui
                    .add_enabled(
                        !blueprint_name.is_empty(),
                        egui::Button::new(&hud_strings.blueprint_load),
                    )
                    .clicked()
                {
                    match save::load_blueprint(&blueprint_name) {
                        Ok(blueprint) => {
                            let voxel_count = blueprint.voxels.len();
                            session.set_active_blueprint(blueprint);
                            session.push_system_message(format!(
                                "{} {} ({voxel_count} voxels)",
                                system_strings.blueprint_loaded, blueprint_name
                            ));
                        }
                        Err(error) => {
                            session.push_system_message(format!(
                                "{} {}: {error}",
                                system_strings.blueprint_load_failed, blueprint_name
                            ));
                        }
                    }
                }
                if ui
                    .add_enabled(
                        has_blueprint && !blueprint_name.is_empty(),
                        egui::Button::new(&hud_strings.blueprint_export),
                    )
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Cosmos Blueprint", &["toml"])
                        .set_file_name(&save::blueprint_file_name(&blueprint_name))
                        .save_file()
                    {
                        let blueprint = active_blueprint
                            .clone()
                            .expect("export button requires an active blueprint");
                        match save::export_blueprint(&path, &blueprint_name, &blueprint) {
                            Ok(exported_path) => {
                                session.push_system_message(format!(
                                    "{} {}",
                                    system_strings.blueprint_exported,
                                    exported_path.display()
                                ));
                            }
                            Err(error) => {
                                session.push_system_message(format!(
                                    "{} {}: {error}",
                                    system_strings.blueprint_export_failed, blueprint_name
                                ));
                            }
                        }
                    }
                }
                if ui.button(&hud_strings.blueprint_import).clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Cosmos Blueprint", &["toml"])
                        .pick_file()
                    {
                        match save::import_blueprint(&path) {
                            Ok(imported) => {
                                *session.blueprint_name_mut() = imported.name;
                                session.set_active_blueprint(imported.blueprint);
                                session.push_system_message(format!(
                                    "{} {}",
                                    system_strings.blueprint_imported,
                                    path.display()
                                ));
                            }
                            Err(error) => {
                                session.push_system_message(format!(
                                    "{} {}: {error}",
                                    system_strings.blueprint_import_failed,
                                    path.display()
                                ));
                            }
                        }
                    }
                }
                if ui
                    .add_enabled(
                        has_blueprint,
                        egui::Button::new(&hud_strings.blueprint_stamp),
                    )
                    .clicked()
                {
                    if session.stamp_active_blueprint() {
                        session.push_system_message(&system_strings.blueprint_stamped);
                    } else {
                        session.push_system_message(&system_strings.blueprint_stamp_failed);
                    }
                }
            });
        });
}
