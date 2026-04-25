use egui::{Align2, Color32, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::compact_panel_frame;

const HINT_COLOR: Color32 = Color32::from_rgb(232, 222, 168);

pub fn draw_hint(ctx: &egui::Context, hud: &SurvivalHudViewModel) {
    let Some(text) = &hud.next_hint else {
        return;
    };
    egui::Area::new("hud_hint".into())
        .anchor(Align2::CENTER_TOP, [0.0, 76.0])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.set_max_width(420.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("◇ {}", hud.next_hint_label))
                            .small()
                            .color(HINT_COLOR.gamma_multiply(0.65)),
                    );
                    ui.label(
                        RichText::new(text)
                            .small()
                            .color(HINT_COLOR)
                            .italics(),
                    );
                });
            });
        });
}
