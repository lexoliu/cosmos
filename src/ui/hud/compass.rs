use egui::{Align2, Color32, RichText};

use crate::interaction::{CompassMarkerKind, SurvivalHudViewModel};
use crate::ui::frames::compact_panel_frame;

/// Draws the top-center cardinal heading, waypoint markers, and looked-at planet badge.
pub fn draw_compass_strip(ctx: &egui::Context, hud: &SurvivalHudViewModel, max_width: f32) {
    egui::Area::new("hud_top_strip".into())
        .anchor(Align2::CENTER_TOP, [0.0, 16.0])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                ui.set_max_width(max_width);
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} {}°",
                            hud.compass.cardinal, hud.compass.heading_degrees
                        ))
                        .strong(),
                    );
                    if let Some(planet) = &hud.compass.looking_at_planet {
                        ui.separator();
                        ui.small(
                            RichText::new(planet)
                                .strong()
                                .color(Color32::from_rgb(130, 200, 255)),
                        );
                    }
                    for marker in &hud.compass.markers {
                        ui.separator();
                        let color = marker_color(marker.kind);
                        let badge = marker_glyph(marker.kind);
                        let text = match marker.bearing_degrees {
                            Some(bearing) => {
                                format!(
                                    "{badge} {} {}m ({bearing}°)",
                                    marker.label, marker.distance_voxels
                                )
                            }
                            None => format!("{badge} {} {}m", marker.label, marker.distance_voxels),
                        };
                        ui.small(RichText::new(text).color(color));
                    }
                });
            });
        });
}

const fn marker_glyph(kind: CompassMarkerKind) -> &'static str {
    match kind {
        CompassMarkerKind::Spawn => "⌂",
        CompassMarkerKind::Bed => "⚑",
        CompassMarkerKind::Death => "✕",
        CompassMarkerKind::Custom => "◆",
        CompassMarkerKind::Planet => "●",
    }
}

const fn marker_color(kind: CompassMarkerKind) -> Color32 {
    match kind {
        CompassMarkerKind::Spawn => Color32::from_rgb(120, 220, 160),
        CompassMarkerKind::Bed => Color32::from_rgb(140, 200, 255),
        CompassMarkerKind::Death => Color32::from_rgb(255, 120, 120),
        CompassMarkerKind::Custom => Color32::from_rgb(255, 214, 102),
        CompassMarkerKind::Planet => Color32::from_rgb(180, 160, 255),
    }
}
