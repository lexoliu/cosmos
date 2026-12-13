use crate::ui::visuals::translucent;
use egui::{Align2, Color32, RichText};

use crate::interaction::{WarningOverlayKind, WarningOverlayViewModel};

pub fn draw_warning_overlay(
    ctx: &egui::Context,
    warning_overlay: &WarningOverlayViewModel,
    frame_index: u32,
) {
    if warning_overlay.entries.is_empty() {
        return;
    }
    let pulse = warning_overlay_pulse(frame_index);
    let screen_rect = ctx.content_rect();
    let vignette_thickness = screen_rect.width().min(screen_rect.height()) * 0.08;
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("warning_vignette"),
    ));
    for entry in &warning_overlay.entries {
        let alpha_f = ((f32::from(entry.strength_percent) / 100.0) * pulse * 120.0)
            .round()
            .clamp(0.0, 255.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let alpha = alpha_f as u8;
        let color = warning_overlay_color(entry.kind, alpha);
        painter.rect_filled(
            egui::Rect::from_min_max(
                screen_rect.min,
                egui::pos2(screen_rect.max.x, screen_rect.min.y + vignette_thickness),
            ),
            0.0,
            color,
        );
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(screen_rect.min.x, screen_rect.max.y - vignette_thickness),
                screen_rect.max,
            ),
            0.0,
            color,
        );
        painter.rect_filled(
            egui::Rect::from_min_max(
                screen_rect.min,
                egui::pos2(screen_rect.min.x + vignette_thickness, screen_rect.max.y),
            ),
            0.0,
            color,
        );
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(screen_rect.max.x - vignette_thickness, screen_rect.min.y),
                screen_rect.max,
            ),
            0.0,
            color,
        );
    }
    egui::Area::new("warning_overlay_text".into())
        .anchor(Align2::CENTER_TOP, [0.0, 84.0])
        .show(ctx, |ui| {
            egui::Frame::window(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for entry in &warning_overlay.entries {
                        ui.colored_label(
                            warning_overlay_color(entry.kind, 255),
                            RichText::new(&entry.label).strong(),
                        );
                    }
                });
            });
        });
}

fn warning_overlay_pulse(frame_index: u32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let phase = (frame_index as f32) * 0.15;
    phase.sin().abs().mul_add(0.35, 0.65)
}

const fn warning_overlay_color(kind: WarningOverlayKind, alpha: u8) -> Color32 {
    match kind {
        WarningOverlayKind::LowHealth => translucent(255, 64, 64, alpha),
        WarningOverlayKind::Freezing => translucent(90, 170, 255, alpha),
        WarningOverlayKind::Overheating => translucent(255, 150, 64, alpha),
        WarningOverlayKind::LowOxygen => translucent(16, 20, 28, alpha),
        WarningOverlayKind::Radiation => translucent(110, 255, 120, alpha),
    }
}
