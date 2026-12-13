use egui::{Align2, Color32, RichText};

use crate::interaction::{SurvivalHazardBand, SurvivalHudViewModel};
use crate::ui::frames::compact_panel_frame;
use crate::ui::visuals::translucent;

/// Width of the corner survival panel, in points.
const SURVIVAL_CLUSTER_WIDTH: f32 = 316.0;
/// How far above the bottom edge the cluster sits.
const QUICKBAR_ROW_CLEARANCE: f32 = 116.0;
/// Width of one meter column so SI readouts (`310.1 K`, `0.00 Sv`) never collide.
const METER_COLUMN_WIDTH: f32 = 52.0;

/// Draws the bottom-left humanoid body silhouette and 5 vertical SI survival meters.
pub fn draw_survival_cluster(ctx: &egui::Context, hud: &SurvivalHudViewModel, frame_index: u32) {
    let meters = [
        SurvivalMeterRow {
            label: &hud.health_label,
            value: hud.health_value,
            display: &hud.health_display,
            band: hud.health_band,
        },
        SurvivalMeterRow {
            label: &hud.hunger_label,
            value: hud.hunger_value,
            display: &hud.hunger_display,
            band: hud.hunger_band,
        },
        SurvivalMeterRow {
            label: &hud.oxygen_label,
            value: hud.oxygen_value,
            display: &hud.oxygen_display,
            band: hud.oxygen_band,
        },
        SurvivalMeterRow {
            label: &hud.body_temperature_label,
            value: hud.body_temperature_value,
            display: &hud.body_temperature_display,
            band: hud.body_temperature_band,
        },
        SurvivalMeterRow {
            label: &hud.radiation_label,
            value: hud.radiation_value,
            display: &hud.radiation_display,
            band: hud.radiation_band,
        },
    ];
    egui::Area::new("survival_cluster".into())
        .anchor(Align2::LEFT_BOTTOM, [16.0, -QUICKBAR_ROW_CLEARANCE])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.set_max_width(SURVIVAL_CLUSTER_WIDTH);
                ui.vertical_centered(|ui| {
                    draw_body_silhouette(ui, &hud.body_silhouette, frame_index);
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

fn draw_body_silhouette(
    ui: &mut egui::Ui,
    body: &crate::interaction::BodySilhouetteViewModel,
    frame_index: u32,
) {
    let desired_size = egui::vec2(68.0, 116.0);
    let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let center_x = rect.center().x;
    let top = rect.top() + 8.0;
    let stroke = egui::Stroke::new(1.0_f32, translucent(255, 255, 255, 36));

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

    let head_color = body_part_display_color(body.head.health_value, frame_index);
    painter.circle_filled(head_center, head_radius, head_color);
    painter.circle_stroke(head_center, head_radius, stroke);

    for (part, part_rect) in [
        (&body.torso, torso_rect),
        (&body.left_arm, left_arm_rect),
        (&body.right_arm, right_arm_rect),
        (&body.left_leg, left_leg_rect),
        (&body.right_leg, right_leg_rect),
    ] {
        let fill = body_part_display_color(part.health_value, frame_index);
        painter.rect_filled(part_rect, 4.0, fill);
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
    display: &'a str,
    band: SurvivalHazardBand,
}

fn draw_vertical_survival_meter(ui: &mut egui::Ui, meter: SurvivalMeterRow<'_>) {
    let bar_size = egui::vec2(16.0, 76.0);
    ui.allocate_ui_with_layout(
        egui::vec2(METER_COLUMN_WIDTH, bar_size.y + 22.0),
        egui::Layout::top_down(egui::Align::Center),
        |ui| {
            let (rect, response) = ui.allocate_exact_size(bar_size, egui::Sense::hover());
            let painter = ui.painter_at(rect);
            let fill_height = rect.height() * f32::from(meter.value.min(100)) / 100.0;
            let fill_rect = egui::Rect::from_min_max(
                egui::pos2(rect.left(), rect.bottom() - fill_height),
                rect.right_bottom(),
            );
            let color = hazard_band_color(meter.band);
            painter.rect_filled(rect, 4.0, translucent(255, 255, 255, 18));
            painter.rect_filled(fill_rect, 4.0, color);
            painter.rect_stroke(
                rect,
                4.0,
                egui::Stroke::new(1.0_f32, translucent(255, 255, 255, 32)),
                egui::StrokeKind::Inside,
            );
            response.on_hover_text(format!("{}: {}", meter.label, meter.display));
            ui.add_space(4.0);
            ui.small(
                RichText::new(meter.display)
                    .strong()
                    .monospace()
                    .color(color),
            );
        },
    );
}

const fn hazard_band_color(band: SurvivalHazardBand) -> Color32 {
    match band {
        SurvivalHazardBand::Safe => Color32::from_rgb(108, 214, 144),
        SurvivalHazardBand::Warning => Color32::from_rgb(224, 180, 74),
        SurvivalHazardBand::Critical => Color32::from_rgb(214, 72, 72),
    }
}

const fn body_part_color(health_value: u16) -> Color32 {
    match health_value {
        76..=u16::MAX => Color32::from_rgb(110, 220, 140),
        41..=75 => Color32::from_rgb(255, 214, 102),
        1..=40 => Color32::from_rgb(255, 110, 110),
        0 => Color32::from_rgb(70, 70, 70),
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn scale_channel(channel: u8, factor: f32) -> u8 {
    (f32::from(channel) * factor).round().clamp(0.0, 255.0) as u8
}

fn body_part_display_color(health_value: u16, frame_index: u32) -> Color32 {
    let base = body_part_color(health_value);
    if health_value == 0 || health_value >= 50 {
        return base;
    }
    #[expect(clippy::cast_precision_loss)]
    let phase = (frame_index as f32 * 0.18).sin().abs();
    let damage_factor: f32 = if health_value < 25 { 0.55 } else { 0.75 };
    let lerp = (1.0 - damage_factor).mul_add(phase, damage_factor);
    Color32::from_rgb(
        scale_channel(base.r(), lerp),
        scale_channel(base.g(), lerp),
        scale_channel(base.b(), lerp),
    )
}
