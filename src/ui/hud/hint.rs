use egui::{Align2, Color32, Pos2, RichText, Shape, Stroke, Vec2};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::compact_panel_frame;

const HINT_ACCENT: Color32 = Color32::from_rgb(242, 216, 134);
const HINT_TEXT: Color32 = Color32::from_rgb(234, 228, 206);

pub fn draw_hint(ctx: &egui::Context, hud: &SurvivalHudViewModel) {
    let Some(text) = &hud.next_hint else {
        return;
    };
    egui::Area::new("hud_hint".into())
        .anchor(Align2::CENTER_TOP, [0.0, 56.0])
        .show(ctx, |ui| {
            compact_panel_frame()
                .inner_margin(egui::Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.set_max_width(420.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let (rect, _) =
                            ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                        let c = rect.center();
                        ui.painter_at(rect).add(Shape::convex_polygon(
                            vec![
                                Pos2::new(c.x, c.y - 4.0),
                                Pos2::new(c.x + 4.0, c.y),
                                Pos2::new(c.x, c.y + 4.0),
                                Pos2::new(c.x - 4.0, c.y),
                            ],
                            HINT_ACCENT,
                            Stroke::NONE,
                        ));
                        ui.label(
                            RichText::new(&hud.next_hint_label)
                                .small()
                                .strong()
                                .color(HINT_ACCENT),
                        );
                        ui.label(RichText::new(text).small().color(HINT_TEXT));
                    });
                });
        });
}
