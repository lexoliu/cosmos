use crate::ui::visuals::translucent;
use egui::{Align2, Color32, CornerRadius, Margin, RichText, Stroke};

use crate::interaction::AchievementToastViewModel;
use crate::ui::frames::with_alpha;

const ACCENT_GOLD: Color32 = Color32::from_rgb(255, 214, 102);

#[derive(Debug, Clone)]
pub struct VisibleToast {
    pub toast: AchievementToastViewModel,
    pub alpha: u8,
}

pub fn draw_toasts(
    ctx: &egui::Context,
    visible_toasts: &[VisibleToast],
    fps_overlay_visible: bool,
) {
    if visible_toasts.is_empty() {
        return;
    }
    let top_offset = if fps_overlay_visible { 50.0 } else { 16.0 };
    egui::Area::new("toast_area".into())
        .anchor(Align2::RIGHT_TOP, [-16.0, top_offset])
        .show(ctx, |ui| {
            for toast in visible_toasts {
                draw_toast(ui, toast);
                ui.add_space(8.0);
            }
        });
}

fn draw_toast(ui: &mut egui::Ui, toast: &VisibleToast) {
    let alpha = toast.alpha;
    let frame = egui::Frame {
        fill: translucent(14, 18, 24, alpha.saturating_sub(40)),
        stroke: Stroke::new(1.0_f32, with_alpha(ACCENT_GOLD, alpha / 2)),
        corner_radius: CornerRadius::same(6),
        inner_margin: Margin::symmetric(12, 8),
        outer_margin: Margin::ZERO,
        shadow: egui::Shadow {
            offset: [0, 3],
            blur: 12,
            spread: 0,
            color: translucent(0, 0, 0, alpha / 3),
        },
    };
    frame.show(ui, |ui| {
        ui.set_min_width(220.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("★")
                    .strong()
                    .size(18.0)
                    .color(with_alpha(ACCENT_GOLD, alpha)),
            );
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(&toast.toast.title)
                        .strong()
                        .color(with_alpha(Color32::WHITE, alpha)),
                );
                if !toast.toast.description.is_empty() {
                    ui.small(
                        RichText::new(&toast.toast.description)
                            .color(with_alpha(Color32::from_gray(220), alpha)),
                    );
                }
            });
        });
    });
}
