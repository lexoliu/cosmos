use egui::{Color32, Pos2, Stroke};

use crate::settings::CrosshairStyle;
use crate::ui::visuals::translucent;

/// Paints a pixel-exact centered vector crosshair with a subtle dark halo so it
/// stays sharp over both bright daylight sky and dark terrain.
pub fn draw_crosshair(ctx: &egui::Context, style: CrosshairStyle, mining_progress: f32) {
    let center = ctx.content_rect().center();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("crosshair_vector"),
    ));
    let halo = Stroke::new(3.0_f32, translucent(8, 12, 18, 170));
    let fg = Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(244, 248, 255, 235));

    if mining_progress > 0.0 {
        // Outside the longest crosshair arm. One turn represents one block.
        let radius = 13.0;
        painter.circle_stroke(center, radius, halo);
        let arc = (0_u8..=48).map(|i| {
            let turn = f32::mul_add(f32::from(i) / 48.0, mining_progress, -0.25);
            center + egui::Vec2::angled(turn * std::f32::consts::TAU) * radius
        });
        painter.add(egui::Shape::line(arc.collect(), fg));
    }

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
