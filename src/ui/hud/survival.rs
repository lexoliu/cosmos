use crate::ui::visuals::translucent;
use egui::{Align2, Color32, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::frames::compact_panel_frame;

/// Width of the corner survival panel, in points.
const SURVIVAL_CLUSTER_WIDTH: f32 = 288.0;
/// How far above the bottom edge the cluster sits.
///
/// Both this and the quickbar are anchored to the bottom, and at any ordinary
/// window width their frames met in the middle. Lifting this one clear of the
/// quickbar row keeps them apart whatever either ends up measuring, which
/// matching their widths by hand did not.
const QUICKBAR_ROW_CLEARANCE: f32 = 108.0;

pub fn draw_survival_cluster(ctx: &egui::Context, hud: &SurvivalHudViewModel, frame_index: u32) {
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
        .anchor(Align2::LEFT_BOTTOM, [16.0, -QUICKBAR_ROW_CLEARANCE])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                // An auto-sized `Area` offers its content the whole window, and
                // `vertical_centered` takes all of it — so without a width this
                // corner panel stretched its frame clear across the screen and
                // dimmed the play area behind it.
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
}

/// Width of one meter column. The bar is narrower than this; the column has to
/// fit the three-digit readout under it, which otherwise spilled into its
/// neighbours and turned the row into a run of collided digits.
const METER_COLUMN_WIDTH: f32 = 30.0;

fn draw_vertical_survival_meter(ui: &mut egui::Ui, meter: SurvivalMeterRow<'_>) {
    let bar_size = egui::vec2(16.0, 76.0);
    // A sized sub-region per meter. Setting the width on the `ui` passed in
    // sizes the whole row, not the column, which is why the readouts still ran
    // into each other; the bar is 16 points wide and "100" is wider than that.
    ui.allocate_ui_with_layout(
        egui::vec2(METER_COLUMN_WIDTH, bar_size.y),
        egui::Layout::top_down(egui::Align::Center),
        |ui| {
            let (rect, response) = ui.allocate_exact_size(bar_size, egui::Sense::hover());
            let painter = ui.painter_at(rect);
            let fill_height = rect.height() * f32::from(meter.value.min(100)) / 100.0;
            let fill_rect = egui::Rect::from_min_max(
                egui::pos2(rect.left(), rect.bottom() - fill_height),
                rect.right_bottom(),
            );
            painter.rect_filled(rect, 4.0, translucent(255, 255, 255, 18));
            painter.rect_filled(fill_rect, 4.0, survival_meter_color(meter.value));
            painter.rect_stroke(
                rect,
                4.0,
                egui::Stroke::new(1.0_f32, translucent(255, 255, 255, 32)),
                egui::StrokeKind::Inside,
            );
            response.on_hover_text(format!("{} {}", meter.label, meter.value));
            ui.add_space(4.0);
            ui.small(RichText::new(meter.value.to_string()).strong().monospace());
        },
    );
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

/// Damaged body parts (health < 50) pulse toward a darker tone so the player
/// notices them without staring at the silhouette. A destroyed part (0 HP)
/// stays solid dark so it doesn't falsely look like it's recovering.
fn body_part_display_color(health_value: u16, frame_index: u32) -> Color32 {
    let base = body_part_color(health_value);
    if health_value == 0 || health_value >= 50 {
        return base;
    }
    let phase = (frame_index as f32 * 0.18).sin().abs();
    let damage_factor = if health_value < 25 { 0.55 } else { 0.75 };
    let lerp = damage_factor + (1.0 - damage_factor) * phase;
    Color32::from_rgb(
        (f32::from(base.r()) * lerp).round() as u8,
        (f32::from(base.g()) * lerp).round() as u8,
        (f32::from(base.b()) * lerp).round() as u8,
    )
}
