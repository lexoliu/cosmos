use egui::{Align2, Color32, FontId, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::compact_panel_frame;
use crate::ui::hud::quickbar::{self, draw_quickbar_slot};
use crate::ui::hud::survival;

/// Gap between hotbar slots, in points.
const SLOT_SPACING: f32 = 5.0;

/// Width the hotbar occupies with `slots` slots, in points.
///
/// Derived rather than written down so the above-hotbar survival strip and
/// layout tests agree with what egui lays out.
#[must_use]
pub fn quickbar_cluster_width(slots: usize) -> f32 {
    let frame = compact_panel_frame();
    let slots = f32::from(u16::try_from(slots).unwrap_or(u16::MAX));
    let content = (slots - 1.0)
        .max(0.0)
        .mul_add(SLOT_SPACING, slots * quickbar::SLOT_WIDTH);
    frame.stroke.width.mul_add(
        2.0,
        content + f32::from(frame.inner_margin.left + frame.inner_margin.right),
    )
}

/// Height the hotbar frame occupies, in points.
#[must_use]
pub fn quickbar_cluster_height() -> f32 {
    let frame = compact_panel_frame();
    frame.stroke.width.mul_add(
        2.0,
        quickbar::SLOT_WIDTH + f32::from(frame.inner_margin.top + frame.inner_margin.bottom),
    )
}

pub fn draw_bottom_cluster(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    hud: &SurvivalHudViewModel,
    bottom_offset: f32,
) {
    if !hud.selected_item_name.is_empty() {
        let name_offset =
            bottom_offset - quickbar_cluster_height() - survival::survival_strip_height(hud) - 16.0;
        egui::Area::new("hud_selected_item_label".into())
            .anchor(Align2::CENTER_BOTTOM, [0.0, name_offset])
            .interactable(false)
            .show(ctx, |ui| {
                compact_panel_frame()
                    .inner_margin(egui::Margin::symmetric(12, 4))
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(&hud.selected_item_name)
                                    .font(FontId::proportional(12.5))
                                    .strong()
                                    .color(Color32::from_rgb(232, 240, 248)),
                            )
                            .extend(),
                        );
                    });
            });
    }

    egui::Area::new("hud_bottom_cluster".into())
        .anchor(Align2::CENTER_BOTTOM, [0.0, bottom_offset])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(SLOT_SPACING, 0.0);
                ui.horizontal_centered(|ui| {
                    for slot in &hud.quickbar {
                        if draw_quickbar_slot(ui, slot).clicked() {
                            session.select_slot(slot.index);
                        }
                    }
                });
            });
        });
}
