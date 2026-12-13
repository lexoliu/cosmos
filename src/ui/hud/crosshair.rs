use egui::{Color32, Pos2, Stroke};

use crate::settings::CrosshairStyle;
use crate::ui::visuals::translucent;

/// Paints a pixel-exact centered vector crosshair with a subtle dark halo so it
/// stays sharp over both bright daylight sky and dark terrain.
pub fn draw_crosshair(ctx: &egui::Context, style: CrosshairStyle) {
    let center = ctx.content_rect().center();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("crosshair_vector"),
    ));
    let halo = Stroke::new(3.0_f32, translucent(8, 12, 18, 170));
    let fg = Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(244, 248, 255, 235));

    match style {
        CrosshairStyle::Plus => {
            let gap = 3.0_f32;
            let len = 8.5_f32;
            let segments = [
                [
                    Pos2::new(center.x - len, center.y),
                    Pos2::new(center.x - gap, center.y),
                ],
                [
                    Pos2::new(center.x + gap, center.y),
                    Pos2::new(center.x + len, center.y),
                ],
                [
                    Pos2::new(center.x, center.y - len),
                    Pos2::new(center.x, center.y - gap),
                ],
                [
                    Pos2::new(center.x, center.y + gap),
                    Pos2::new(center.x, center.y + len),
                ],
            ];
            for seg in segments {
                painter.line_segment(seg, halo);
                painter.line_segment(seg, fg);
            }
            painter.circle_filled(center, 1.2, translucent(244, 248, 255, 210));
        }
        CrosshairStyle::Dot => {
            painter.circle_filled(center, 3.0, translucent(8, 12, 18, 175));
            painter.circle_filled(center, 1.8, Color32::from_rgb(244, 248, 255));
        }
        CrosshairStyle::Ring => {
            painter.circle_stroke(center, 6.5, halo);
            painter.circle_stroke(center, 6.5, fg);
            painter.circle_filled(center, 1.4, Color32::from_rgb(244, 248, 255));
        }
    }
}
