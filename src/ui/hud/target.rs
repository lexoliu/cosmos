use egui::{Align2, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::{compact_panel_frame, draw_hud_chip};

pub fn draw_target(
    ctx: &egui::Context,
    hud: &SurvivalHudViewModel,
    hud_ctx: &super::InGameHudContext<'_>,
) {
    if !hud.target.visible && hud.target_diagnostics.is_none() {
        return;
    }
    egui::Area::new("target_diagnostics".into())
        .anchor(Align2::CENTER_CENTER, [0.0, 56.0])
        .interactable(false)
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                ui.horizontal(|ui| {
                    if hud.target.visible {
                        ui.label(RichText::new(&hud.target.title).strong());
                    }
                    for (binding, button, action) in [
                        (
                            hud_ctx.controls.primary_action,
                            hud_ctx.gamepad.break_target,
                            &hud.target.left_click_hint,
                        ),
                        (
                            hud_ctx.controls.secondary_action,
                            hud_ctx.gamepad.interact_target,
                            &hud.target.right_click_hint,
                        ),
                    ] {
                        if let Some(verb) = action {
                            let label = if hud_ctx.hud_overlay.gamepad_prompts {
                                std::borrow::Cow::Borrowed(button.label())
                            } else {
                                std::borrow::Cow::Owned(binding.localized_label(hud_ctx.localizer))
                            };
                            draw_hud_chip(ui, &label, false);
                            ui.label(verb);
                        }
                    }
                });
                if let Some(details) = &hud.target_diagnostics {
                    ui.horizontal_wrapped(|ui| {
                        for line in &details.lines {
                            draw_hud_chip(ui, line, false);
                        }
                    });
                }
            });
        });
}
