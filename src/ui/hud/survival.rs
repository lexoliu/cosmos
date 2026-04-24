use egui::{Align2, Color32, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::compact_panel_frame;

pub fn draw_survival_cluster(ctx: &egui::Context, hud: &SurvivalHudViewModel) {
    let meters = [
        SurvivalMeterRow {
            label: &hud.health_label,
            value: hud.health_value,
        },
        SurvivalMeterRow {
            label: &hud.hunger_label,
            value: hud.hunger_value,
        },
        SurvivalMeterRow {
            label: &hud.oxygen_label,
            value: hud.oxygen_value,
        },
        SurvivalMeterRow {
            label: &hud.body_temperature_label,
            value: hud.body_temperature_value,
        },
        SurvivalMeterRow {
            label: &hud.radiation_label,
            value: hud.radiation_value,
        },
    ];
    egui::Area::new("survival_cluster".into())
        .anchor(Align2::LEFT_BOTTOM, [16.0, -16.0])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    draw_body_silhouette(ui, &hud.body_silhouette);
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    for meter in meters {
                        draw_vertical_survival_meter(ui, meter);
                    }
                });
                if let Some(coordinates) = &hud.coordinates {
                    ui.add_space(6.0);
                    ui.small(coordinates);
                }
            });
        });
}

fn draw_body_silhouette(ui: &mut egui::Ui, body: &crate::interaction::BodySilhouetteViewModel) {
    let desired_size = egui::vec2(68.0, 116.0);
    let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let center_x = rect.center().x;
    let top = rect.top() + 8.0;
    let stroke = egui::Stroke::new(1.0, Color32::from_rgba_premultiplied(255, 255, 255, 36));

    let head_center = egui::pos2(center_x, top + 9.0);
    let head_radius = 9.0;
    let torso_rect =
        egui::Rect::from_center_size(egui::pos2(center_x, top + 39.0), egui::vec2(18.0, 30.0));
    let left_arm_rect = egui::Rect::from_center_size(
        egui::pos2(center_x - 16.0, top + 39.0),
        egui::vec2(10.0, 30.0),
    );
    let right_arm_rect = egui::Rect::from_center_size(
        egui::pos2(center_x + 16.0, top + 39.0),
        egui::vec2(10.0, 30.0),
    );
    let left_leg_rect = egui::Rect::from_center_size(
        egui::pos2(center_x - 7.0, top + 78.0),
        egui::vec2(10.0, 34.0),
    );
    let right_leg_rect = egui::Rect::from_center_size(
        egui::pos2(center_x + 7.0, top + 78.0),
        egui::vec2(10.0, 34.0),
    );

    painter.circle_filled(head_center, head_radius, body_part_color(body.head.health_value));
    painter.circle_stroke(head_center, head_radius, stroke);

    for (part, part_rect) in [
        (&body.torso, torso_rect),
        (&body.left_arm, left_arm_rect),
        (&body.right_arm, right_arm_rect),
        (&body.left_leg, left_leg_rect),
        (&body.right_leg, right_leg_rect),
    ] {
        painter.rect_filled(part_rect, 4.0, body_part_color(part.health_value));
        painter.rect_stroke(part_rect, 4.0, stroke, egui::StrokeKind::Inside);
    }

    if let Some(pointer) = response.hover_pos() {
        let hover_text = if pointer.distance(head_center) <= head_radius {
            Some(format!("{} {}", body.head.label, body.head.health_value))
        } else {
            [
                (&body.torso, torso_rect),
                (&body.left_arm, left_arm_rect),
                (&body.right_arm, right_arm_rect),
                (&body.left_leg, left_leg_rect),
                (&body.right_leg, right_leg_rect),
            ]
            .iter()
            .find(|(_, part_rect)| part_rect.contains(pointer))
            .map(|(part, _)| format!("{} {}", part.label, part.health_value))
        };
        if let Some(hover_text) = hover_text {
            response.on_hover_text(hover_text);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SurvivalMeterRow<'a> {
    label: &'a str,
    value: u16,
}

fn draw_vertical_survival_meter(ui: &mut egui::Ui, meter: SurvivalMeterRow<'_>) {
    let bar_size = egui::vec2(16.0, 76.0);
    ui.vertical_centered(|ui| {
        let (rect, response) = ui.allocate_exact_size(bar_size, egui::Sense::hover());
        let painter = ui.painter_at(rect);
        let fill_height = rect.height() * f32::from(meter.value.min(100)) / 100.0;
        let fill_rect = egui::Rect::from_min_max(
            egui::pos2(rect.left(), rect.bottom() - fill_height),
            rect.right_bottom(),
        );
        painter.rect_filled(rect, 4.0, Color32::from_rgba_premultiplied(255, 255, 255, 18));
        painter.rect_filled(fill_rect, 4.0, survival_meter_color(meter.value));
        painter.rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.0, Color32::from_rgba_premultiplied(255, 255, 255, 32)),
            egui::StrokeKind::Inside,
        );
        response.on_hover_text(format!("{} {}", meter.label, meter.value));
        ui.add_space(4.0);
        ui.small(RichText::new(meter.value.to_string()).strong().monospace());
    });
}

fn survival_meter_color(value: u16) -> Color32 {
    match value {
        0..=25 => Color32::from_rgb(214, 72, 72),
        26..=50 => Color32::from_rgb(224, 180, 74),
        _ => Color32::from_rgb(108, 214, 144),
    }
}

fn body_part_color(health_value: u16) -> Color32 {
    match health_value {
        76..=u16::MAX => Color32::from_rgb(110, 220, 140),
        41..=75 => Color32::from_rgb(255, 214, 102),
        1..=40 => Color32::from_rgb(255, 110, 110),
        0 => Color32::from_rgb(70, 70, 70),
    }
}
