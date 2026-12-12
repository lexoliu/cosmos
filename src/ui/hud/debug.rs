use egui::{Align2, RichText};

use crate::interaction::DebugOverlayViewModel;

pub fn draw_debug_overlay(ctx: &egui::Context, debug_overlay: &DebugOverlayViewModel) {
    egui::Area::new("debug_overlay".into())
        .anchor(Align2::LEFT_TOP, [16.0, 16.0])
        .show(ctx, |ui| {
            egui::Frame::window(ui.style()).show(ui, |ui| {
                ui.set_min_width(320.0);
                ui.label(RichText::new(&debug_overlay.title).strong());
                for line in &debug_overlay.lines {
                    ui.small(line);
                }
            });
        });
}
