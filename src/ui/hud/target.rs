use egui::{Align2, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::{compact_panel_frame, draw_hud_chip};

pub fn draw_target_diagnostics(ctx: &egui::Context, hud: &SurvivalHudViewModel) {
    if !hud.target.visible && hud.target_diagnostics.is_none() {
        return;
    }
    egui::Area::new("target_diagnostics".into())
        .anchor(Align2::CENTER_CENTER, [0.0, 56.0])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                ui.vertical_centered(|ui| {
                    if hud.target.visible {
                        ui.label(RichText::new(&hud.target.title).strong());
                        if let Some(subtitle) = &hud.target.subtitle {
                            ui.small(RichText::new(subtitle).weak());
                        }
                    }
                    ui.horizontal_wrapped(|ui| {
                        if let Some(left_click_hint) = &hud.target.left_click_hint {
                            draw_hud_chip(ui, left_click_hint, true);
                        }
                        if let Some(right_click_hint) = &hud.target.right_click_hint {
                            draw_hud_chip(ui, right_click_hint, false);
                        }
                    });
                    if let Some(target_diagnostics) = &hud.target_diagnostics {
                        if hud.target.visible {
                            ui.add_space(2.0);
                        }
                        ui.horizontal_wrapped(|ui| {
                            for line in &target_diagnostics.lines {
                                draw_hud_chip(ui, line, false);
                            }
                        });
                    }
                });
            });
        });
}
