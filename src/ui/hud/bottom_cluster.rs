use egui::{Align2, Color32, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::compact_panel_frame;
use crate::ui::hud::quickbar::draw_quickbar_slot;

/// Width of the quickbar cluster, in points.
///
/// `hud/mod.rs` positions the chat area against this figure while the panel
/// itself capped at 640, so the quickbar was 170 points wider than everything
/// else believed and ran underneath the survival cluster in the corner.
pub const QUICKBAR_CLUSTER_WIDTH: f32 = 468.0;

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
                ui.set_max_width(QUICKBAR_CLUSTER_WIDTH);
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 3.0);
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
