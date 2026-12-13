use egui::{Align2, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::{compact_panel_frame, draw_hud_chip};

pub fn draw_target_diagnostics(ctx: &egui::Context, hud: &SurvivalHudViewModel) {
    let Some(target_diagnostics) = &hud.target_diagnostics else {
        return;
    };
    egui::Area::new("target_diagnostics".into())
        .anchor(Align2::CENTER_CENTER, [0.0, 56.0])
        .interactable(false)
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                ui.vertical_centered(|ui| {
                    if hud.target.visible {
                        ui.label(RichText::new(&hud.target.title).strong());
                    }
                    ui.horizontal_wrapped(|ui| {
                        for line in &target_diagnostics.lines {
                            draw_hud_chip(ui, line, false);
                        }
                    });
                });
            });
        });
}
