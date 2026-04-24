use egui::{Align2, RichText};

use crate::settings::CrosshairStyle;

pub fn draw_crosshair(ctx: &egui::Context, style: CrosshairStyle) {
    egui::Area::new("crosshair".into())
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            let crosshair = match style {
                CrosshairStyle::Plus => RichText::new("+").size(24.0).strong(),
                CrosshairStyle::Dot => RichText::new("•").size(28.0).strong(),
                CrosshairStyle::Ring => RichText::new("◦").size(28.0).strong(),
            };
            ui.label(crosshair);
        });
}
