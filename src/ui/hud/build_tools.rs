use std::time::{SystemTime, UNIX_EPOCH};

use egui::{Align2, Color32, Rect, RichText, Vec2};

use crate::blueprint::{
    BLUEPRINT_EXTENSION, MAX_QR_PAYLOAD_BYTES, PortableBlueprint, QrMatrix, export_cosmosbp,
    import_cosmosbp,
};
use crate::i18n::Localizer;
use crate::interaction::{Blueprint, BrushShape, BuildBrush, MirrorPlane, SurvivalHudViewModel};
use crate::save;
use crate::ui::visuals::{accent_color, game_panel_frame};

fn blueprint_qr_temp_id() -> egui::Id {
    egui::Id::new("blueprint_qr_preview_matrix")
}

/// Renders the build tools, symmetry, and blueprint/QR sharing panel.
pub fn draw_build_tools(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    hud: &SurvivalHudViewModel,
    localizer: &Localizer,
    author_pubkey: [u8; 32],
) {
    let none_label = localizer.get("hud.blueprint_none");
    egui::Window::new("build_tools_panel")
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .default_width(320.0)
        .anchor(Align2::RIGHT_BOTTOM, [-20.0, -20.0])
        .frame(game_panel_frame())
        .show(ctx, |ui| {
            ui.label(
                RichText::new(&hud.build_tools.title)
                    .heading()
                    .color(accent_color()),
            );
            ui.separator();
            draw_brush_controls(ui, session, hud);
            ui.separator();
            let active_blueprint = session.active_blueprint().cloned();
            draw_blueprint_selection(
                ui,
                session,
                localizer,
                none_label,
                active_blueprint.as_ref(),
            );
            let blueprint_name = session.blueprint_name().trim().to_owned();
            draw_blueprint_actions(
                ui,
                ctx,
                session,
                localizer,
                active_blueprint.as_ref(),
                &blueprint_name,
                author_pubkey,
            );
        });

    draw_blueprint_qr_modal(ctx, localizer);
}

fn draw_brush_controls(
    ui: &mut egui::Ui,
    session: &mut crate::ingame::InGameSession,
    hud: &SurvivalHudViewModel,
) {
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
}

fn draw_blueprint_selection(
    ui: &mut egui::Ui,
    session: &mut crate::ingame::InGameSession,
    localizer: &Localizer,
    none_label: &str,
    active_blueprint: Option<&Blueprint>,
) {
    let selection = session.blueprint_selection();
    let selection_value = selection.map_or_else(
        || none_label.to_owned(),
        |selection| {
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
        },
    );
    ui.label(format!(
        "{}: {}",
        localizer.get("hud.blueprint_selection"),
        selection_value
    ));
    let active_value = active_blueprint.map_or_else(
        || none_label.to_owned(),
        |blueprint| {
            format!(
                "{}x{}x{} / {}",
                blueprint.size[0],
                blueprint.size[1],
                blueprint.size[2],
                blueprint.voxels.len()
            )
        },
    );
    ui.label(format!(
        "{}: {}",
        localizer.get("hud.blueprint_active"),
        active_value
    ));
    ui.horizontal(|ui| {
        ui.label(localizer.get("hud.blueprint_name"));
        ui.add(egui::TextEdit::singleline(session.blueprint_name_mut()).desired_width(144.0));
    });
    ui.horizontal_wrapped(|ui| {
        if let Some(target) = session.target() {
            if ui.button(localizer.get("hud.blueprint_start")).clicked() {
                session.start_blueprint_selection(target.hit);
            }
            if ui.button(localizer.get("hud.blueprint_end")).clicked() {
                session.finish_blueprint_selection(target.hit);
            }
        }
        if ui.button(localizer.get("hud.blueprint_clear")).clicked() {
            session.clear_blueprint_selection();
        }
    });
    let can_capture = selection.is_some_and(|selection| selection.capturable);
    if ui
        .add_enabled(
            can_capture,
            egui::Button::new(localizer.get("hud.blueprint_capture")),
        )
        .clicked()
    {
        let _ = session.capture_blueprint_selection();
    }
}

fn draw_blueprint_actions(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    localizer: &Localizer,
    active_blueprint: Option<&Blueprint>,
    blueprint_name: &str,
    author_pubkey: [u8; 32],
) {
    ui.horizontal_wrapped(|ui| {
        let has_blueprint = active_blueprint.is_some();
        let has_name = !blueprint_name.is_empty();
        if ui
            .add_enabled(
                has_blueprint && has_name,
                egui::Button::new(localizer.get("hud.blueprint_save")),
            )
            .clicked()
            && let Some(blueprint) = active_blueprint
        {
            save_blueprint_to_library(session, localizer, blueprint_name, blueprint);
        }
        if ui
            .add_enabled(
                has_name,
                egui::Button::new(localizer.get("hud.blueprint_load")),
            )
            .clicked()
        {
            load_blueprint_from_library(session, localizer, blueprint_name);
        }
        if ui
            .add_enabled(
                has_blueprint && has_name,
                egui::Button::new(localizer.get("hud.blueprint_export")),
            )
            .clicked()
            && let Some(blueprint) = active_blueprint
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("Cosmos Blueprint", &[BLUEPRINT_EXTENSION])
                .set_file_name(format!("{blueprint_name}.{BLUEPRINT_EXTENSION}"))
                .save_file()
        {
            export_blueprint_file(
                session,
                localizer,
                blueprint_name,
                author_pubkey,
                blueprint,
                &path,
            );
        }
        if ui.button(localizer.get("hud.blueprint_import")).clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("Cosmos Blueprint", &[BLUEPRINT_EXTENSION, "toml"])
                .pick_file()
        {
            import_blueprint_file(session, localizer, &path);
        }
        if ui
            .add_enabled(
                has_blueprint && has_name,
                egui::Button::new(localizer.get("hud.blueprint_qr")),
            )
            .clicked()
            && let Some(blueprint) = active_blueprint
        {
            generate_blueprint_qr(
                ctx,
                session,
                localizer,
                blueprint_name,
                author_pubkey,
                blueprint,
            );
        }
        if ui
            .add_enabled(
                has_blueprint,
                egui::Button::new(localizer.get("hud.blueprint_stamp")),
            )
            .clicked()
        {
            if session.stamp_active_blueprint() {
                session.push_system_message(localizer.get("system.blueprint_stamped"));
            } else {
                session.push_system_message(localizer.get("system.blueprint_stamp_failed"));
            }
        }
    });
}

fn save_blueprint_to_library(
    session: &mut crate::ingame::InGameSession,
    localizer: &Localizer,
    blueprint_name: &str,
    blueprint: &Blueprint,
) {
    match save::save_blueprint(blueprint_name, blueprint) {
        Ok(_) => session.push_system_message(format!(
            "{} {blueprint_name}",
            localizer.get("system.blueprint_saved"),
        )),
        Err(error) => session.push_system_message(format!(
            "{} {blueprint_name}: {error}",
            localizer.get("system.blueprint_save_failed"),
        )),
    }
}

fn load_blueprint_from_library(
    session: &mut crate::ingame::InGameSession,
    localizer: &Localizer,
    blueprint_name: &str,
) {
    match save::load_blueprint(blueprint_name) {
        Ok(blueprint) => {
            let voxel_count = blueprint.voxels.len();
            session.set_active_blueprint(blueprint);
            session.push_system_message(format!(
                "{} {blueprint_name} ({voxel_count} voxels)",
                localizer.get("system.blueprint_loaded"),
            ));
        }
        Err(error) => session.push_system_message(format!(
            "{} {blueprint_name}: {error}",
            localizer.get("system.blueprint_load_failed"),
        )),
    }
}

fn export_blueprint_file(
    session: &mut crate::ingame::InGameSession,
    localizer: &Localizer,
    blueprint_name: &str,
    author_pubkey: [u8; 32],
    blueprint: &Blueprint,
    path: &std::path::Path,
) {
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let portable = PortableBlueprint::from_sparse_blueprint(
        blueprint_name,
        author_pubkey,
        now_unix,
        blueprint,
    );
    match portable.and_then(|bp| export_cosmosbp(path, &bp, session.materials())) {
        Ok(exported_path) => session.push_system_message(format!(
            "{} {}",
            localizer.get("system.blueprint_exported"),
            exported_path.display()
        )),
        Err(error) => session.push_system_message(format!(
            "{} {blueprint_name}: {error}",
            localizer.get("system.blueprint_export_failed"),
        )),
    }
}

fn import_blueprint_file(
    session: &mut crate::ingame::InGameSession,
    localizer: &Localizer,
    path: &std::path::Path,
) {
    let result = if path.extension().and_then(|e| e.to_str()) == Some(BLUEPRINT_EXTENSION) {
        import_cosmosbp(path, session.materials())
            .and_then(|portable| {
                let sparse = portable.to_sparse_blueprint()?;
                Ok((portable.name, sparse))
            })
            .map_err(|error| error.to_string())
    } else {
        save::import_blueprint(path)
            .map(|imported| (imported.name, imported.blueprint))
            .map_err(|error| error.to_string())
    };
    match result {
        Ok((name, blueprint)) => {
            *session.blueprint_name_mut() = name;
            session.set_active_blueprint(blueprint);
            session.push_system_message(format!(
                "{} {}",
                localizer.get("system.blueprint_imported"),
                path.display()
            ));
        }
        Err(error) => session.push_system_message(format!(
            "{} {}: {error}",
            localizer.get("system.blueprint_import_failed"),
            path.display()
        )),
    }
}

fn generate_blueprint_qr(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    localizer: &Localizer,
    blueprint_name: &str,
    author_pubkey: [u8; 32],
    blueprint: &Blueprint,
) {
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let qr_result = PortableBlueprint::from_sparse_blueprint(
        blueprint_name,
        author_pubkey,
        now_unix,
        blueprint,
    )
    .and_then(|portable| portable.generate_qr_matrix(session.materials()));
    match qr_result {
        Ok(matrix) => {
            ctx.memory_mut(|mem| {
                mem.data.insert_temp(blueprint_qr_temp_id(), Some(matrix));
            });
        }
        Err(crate::blueprint::BlueprintLoadError::QrPayloadTooLarge { bytes, max }) => {
            session.push_system_message(localizer.format(
                "hud.blueprint_qr_too_large",
                &[("bytes", &bytes.to_string()), ("max", &max.to_string())],
            ));
        }
        Err(error) => {
            session.push_system_message(format!(
                "{} {blueprint_name}: {error}",
                localizer.get("system.blueprint_export_failed"),
            ));
        }
    }
}

fn draw_blueprint_qr_modal(ctx: &egui::Context, localizer: &Localizer) {
    let qr_matrix: Option<QrMatrix> = ctx
        .memory(|mem| {
            mem.data
                .get_temp::<Option<QrMatrix>>(blueprint_qr_temp_id())
        })
        .flatten();
    if let Some(matrix) = qr_matrix {
        let mut open = true;
        egui::Window::new(localizer.get("hud.blueprint_qr"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(game_panel_frame())
            .show(ctx, |ui| {
                ui.label(localizer.format(
                    "hud.blueprint_qr_ready",
                    &[
                        ("bytes", &matrix.payload_bytes.to_string()),
                        ("max", &MAX_QR_PAYLOAD_BYTES.to_string()),
                    ],
                ));
                draw_qr_matrix(ui, &matrix);
            });
        if !open {
            ctx.memory_mut(|mem| {
                mem.data
                    .insert_temp::<Option<QrMatrix>>(blueprint_qr_temp_id(), None);
            });
        }
    }
}

#[expect(clippy::cast_precision_loss)]
fn draw_qr_matrix(ui: &mut egui::Ui, matrix: &QrMatrix) {
    let quiet = 2usize;
    let total_modules = matrix.width + quiet * 2;
    let side = 196.0_f32;
    let module_size = side / total_modules as f32;
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(side), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, Color32::WHITE);
    for y in 0..matrix.width {
        for x in 0..matrix.width {
            if matrix.modules[y * matrix.width + x] {
                let min = rect.min
                    + Vec2::new(
                        (x + quiet) as f32 * module_size,
                        (y + quiet) as f32 * module_size,
                    );
                let cell = Rect::from_min_size(min, Vec2::splat(module_size));
                painter.rect_filled(cell, 0.0, Color32::BLACK);
            }
        }
    }
}
