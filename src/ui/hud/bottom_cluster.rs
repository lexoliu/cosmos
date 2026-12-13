use egui::{Align2, Color32, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::compact_panel_frame;
use crate::ui::hud::quickbar::{self, draw_quickbar_slot};

/// Gap between quickbar slots, in points.
const SLOT_SPACING: f32 = 6.0;
/// Vertical gap inside a slot's column, in points.
const SLOT_ROW_SPACING: f32 = 3.0;

/// Width the quickbar occupies with `slots` slots, in points.
///
/// Derived rather than written down. `hud/mod.rs` positions the chat panel and
/// the compass against this figure, and when it was a constant it disagreed
/// with what egui actually laid out -- the panel asked for `set_max_width`,
/// which bounds the space offered to a horizontal row but does not shrink a
/// row that overflows it, so the quickbar quietly ran 180 points wider than
/// every other part of the HUD believed and slid under the survival cluster.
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

pub fn draw_bottom_cluster(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    hud: &SurvivalHudViewModel,
    bottom_offset: f32,
) {
    egui::Area::new("hud_bottom_cluster".into())
        .anchor(Align2::CENTER_BOTTOM, [0.0, bottom_offset])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(SLOT_SPACING, SLOT_ROW_SPACING);
                ui.horizontal_centered(|ui| {
                    for slot in &hud.quickbar {
                        if draw_quickbar_slot(ui, slot).clicked() {
                            session.select_slot(slot.index);
                        }
                    }
                });
                ui.add_space(2.0);
                if !hud.selected_item_name.is_empty() {
                    ui.small(
                        RichText::new(&hud.selected_item_name)
                            .strong()
                            .color(Color32::from_gray(232)),
                    );
                }
            });
        });
}
