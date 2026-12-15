use egui::{Align2, Color32, FontId, RichText};

use crate::interaction::DebugOverlayViewModel;
use crate::ui::frames::compact_panel_frame;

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

/// Draws a lightweight top-right FPS & frame-time badge toggled via `ToggleFpsOverlay` (`F6`).
pub fn draw_fps_overlay(ctx: &egui::Context, smoothed_fps: f32) {
    let (fps_text, fps_color, ms_text) = if smoothed_fps > 0.05 && smoothed_fps.is_finite() {
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let rounded_fps = smoothed_fps.clamp(0.0, f32::from(u16::MAX)).round() as u16;
        let frame_ms = 1000.0 / smoothed_fps;
        let color = if smoothed_fps >= 58.0 {
            Color32::from_rgb(134, 239, 172)
        } else if smoothed_fps >= 30.0 {
            Color32::from_rgb(252, 211, 77)
        } else {
            Color32::from_rgb(248, 113, 113)
        };
        (
            format!("{rounded_fps} FPS"),
            color,
            Some(format!("{frame_ms:.1} ms")),
        )
    } else {
        ("-- FPS".to_owned(), Color32::from_rgb(192, 210, 228), None)
    };

    egui::Area::new("hud_fps_overlay".into())
        .anchor(Align2::RIGHT_TOP, [-14.0, 14.0])
        .interactable(false)
        .show(ctx, |ui| {
            compact_panel_frame()
                .inner_margin(egui::Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            RichText::new(fps_text)
                                .font(FontId::monospace(11.5))
                                .strong()
                                .color(fps_color),
                        );
                        if let Some(ms_text) = ms_text {
                            ui.label(
                                RichText::new(ms_text)
                                    .font(FontId::monospace(11.0))
                                    .color(Color32::from_rgb(192, 210, 228)),
                            );
                        }
                    });
                });
        });
}
