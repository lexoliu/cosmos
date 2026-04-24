use egui::{Align2, Color32, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::compact_panel_frame;

pub fn draw_compass_strip(ctx: &egui::Context, hud: &SurvivalHudViewModel, max_width: f32) {
    egui::Area::new("hud_top_strip".into())
        .anchor(Align2::CENTER_TOP, [0.0, 16.0])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.set_max_width(max_width);
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} {}°",
                            hud.compass.cardinal, hud.compass.heading_degrees
                        ))
                        .strong(),
                    );
                    for marker in &hud.compass.markers {
                        ui.separator();
                        ui.small(format!("{} {}m", marker.label, marker.distance_voxels));
                    }
                    if let Some(next_hint) = &hud.next_hint {
                        ui.separator();
                        ui.small(
                            RichText::new(format!("{}: {}", hud.next_hint_label, next_hint))
                                .italics()
                                .color(Color32::from_rgb(214, 214, 176)),
                        );
                    }
                });
            });
        });
}
