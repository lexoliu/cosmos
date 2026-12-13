use egui::{Align2, Color32, FontId, Pos2, RichText, Shape, Stroke, Vec2};

use crate::interaction::{CompassMarkerKind, SurvivalHudViewModel};
use crate::ui::frames::compact_panel_frame;

/// Draws the top-center cardinal heading, vector-icon waypoint markers, and
/// looked-at planet badge.
pub fn draw_compass_strip(ctx: &egui::Context, hud: &SurvivalHudViewModel, max_width: f32) {
    egui::Area::new("hud_top_strip".into())
        .anchor(Align2::CENTER_TOP, [0.0, 14.0])
        .show(ctx, |ui| {
            compact_panel_frame()
                .inner_margin(egui::Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.set_max_width(max_width);
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} {:03}°",
                                hud.compass.cardinal, hud.compass.heading_degrees
                            ))
                            .font(FontId::monospace(13.0))
                            .strong()
                            .color(Color32::from_rgb(234, 242, 250)),
                        );
                        if let Some(planet) = &hud.compass.looking_at_planet {
                            ui.separator();
                            draw_marker_icon(
                                ui,
                                CompassMarkerKind::Planet,
                                Color32::from_rgb(132, 206, 255),
                            );
                            ui.small(
                                RichText::new(planet)
                                    .strong()
                                    .color(Color32::from_rgb(142, 212, 255)),
                            );
                        }
                        for marker in &hud.compass.markers {
                            ui.separator();
                            let color = marker_color(marker.kind);
                            draw_marker_icon(ui, marker.kind, color);
                            let text = marker.bearing_degrees.map_or_else(
                                || format!("{} {}m", marker.label, marker.distance_voxels),
                                |bearing| {
                                    format!(
                                        "{} {}m ({bearing}°)",
                                        marker.label, marker.distance_voxels
                                    )
                                },
                            );
                            ui.small(RichText::new(text).color(color));
                        }
                    });
                });
        });
}

/// Paints crisp vector icons so waypoints never fall back to missing-glyph tofu boxes.
fn draw_marker_icon(ui: &mut egui::Ui, kind: CompassMarkerKind, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(11.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let c = rect.center();
    let stroke = Stroke::new(1.3_f32, color);

    match kind {
        CompassMarkerKind::Spawn => {
            // Crisp miniature house / home beacon silhouette.
            let roof = vec![
                Pos2::new(c.x - 4.5, c.y - 0.5),
                Pos2::new(c.x, c.y - 4.5),
                Pos2::new(c.x + 4.5, c.y - 0.5),
            ];
            painter.add(Shape::line(roof, stroke));
            let base = egui::Rect::from_min_max(
                Pos2::new(c.x - 3.2, c.y - 0.2),
                Pos2::new(c.x + 3.2, c.y + 4.2),
            );
            painter.rect_stroke(base, 0.5, stroke, egui::StrokeKind::Inside);
        }
        CompassMarkerKind::Bed => {
            // Flag icon.
            painter.line_segment(
                [
                    Pos2::new(c.x - 3.0, c.y + 4.5),
                    Pos2::new(c.x - 3.0, c.y - 4.5),
                ],
                stroke,
            );
            painter.add(Shape::convex_polygon(
                vec![
                    Pos2::new(c.x - 3.0, c.y - 4.5),
                    Pos2::new(c.x + 4.0, c.y - 2.2),
                    Pos2::new(c.x - 3.0, c.y),
                ],
                color,
                Stroke::NONE,
            ));
        }
        CompassMarkerKind::Death => {
            // Crisp X mark.
            painter.line_segment(
                [
                    Pos2::new(c.x - 3.5, c.y - 3.5),
                    Pos2::new(c.x + 3.5, c.y + 3.5),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + 3.5, c.y - 3.5),
                    Pos2::new(c.x - 3.5, c.y + 3.5),
                ],
                stroke,
            );
        }
        CompassMarkerKind::Custom => {
            // Filled diamond waypoint.
            painter.add(Shape::convex_polygon(
                vec![
                    Pos2::new(c.x, c.y - 4.2),
                    Pos2::new(c.x + 4.2, c.y),
                    Pos2::new(c.x, c.y + 4.2),
                    Pos2::new(c.x - 4.2, c.y),
                ],
                color,
                Stroke::NONE,
            ));
        }
        CompassMarkerKind::Planet => {
            // Planet disc with subtle ring.
            painter.circle_filled(c, 3.0, color);
            painter.line_segment(
                [
                    Pos2::new(c.x - 5.0, c.y + 1.5),
                    Pos2::new(c.x + 5.0, c.y - 1.5),
                ],
                Stroke::new(1.0_f32, color),
            );
        }
    }
}

const fn marker_color(kind: CompassMarkerKind) -> Color32 {
    match kind {
        CompassMarkerKind::Spawn => Color32::from_rgb(112, 224, 156),
        CompassMarkerKind::Bed => Color32::from_rgb(132, 202, 255),
        CompassMarkerKind::Death => Color32::from_rgb(255, 118, 118),
        CompassMarkerKind::Custom => Color32::from_rgb(255, 214, 102),
        CompassMarkerKind::Planet => Color32::from_rgb(168, 198, 255),
    }
}
