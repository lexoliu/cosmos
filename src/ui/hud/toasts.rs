use egui::{Align2, Color32, RichText};

use crate::interaction::AchievementToastViewModel;
use crate::ui::frames::with_alpha;

#[derive(Debug, Clone)]
pub struct VisibleToast {
    pub toast: AchievementToastViewModel,
    pub alpha: u8,
}

pub fn draw_toasts(ctx: &egui::Context, visible_toasts: &[VisibleToast]) {
    egui::Area::new("toast_area".into())
        .anchor(Align2::RIGHT_TOP, [-16.0, 16.0])
        .show(ctx, |ui| {
            for toast in visible_toasts {
                egui::Frame {
                    fill: Color32::from_rgba_premultiplied(14, 18, 24, toast.alpha / 2),
                    stroke: egui::Stroke::new(
                        1.0,
                        Color32::from_rgba_premultiplied(255, 255, 255, toast.alpha / 5),
                    ),
                    inner_margin: egui::Margin::symmetric(10, 6),
                    ..Default::default()
                }
                .show(ui, |ui| {
                    ui.set_min_width(176.0);
                    ui.label(
                        RichText::new(&toast.toast.title)
                            .strong()
                            .color(with_alpha(Color32::WHITE, toast.alpha)),
                    );
                    ui.small(
                        RichText::new(&toast.toast.description)
                            .color(with_alpha(Color32::from_gray(220), toast.alpha)),
                    );
                });
                ui.add_space(8.0);
            }
        });
}
