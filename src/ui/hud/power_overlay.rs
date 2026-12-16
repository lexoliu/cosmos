//! Compact power grid status badge for machine panels and HUD overlays.

use egui::{Color32, CornerRadius, FontId, Margin, Pos2, RichText, Shape, Stroke, Vec2};

use crate::ui::visuals::translucent;

/// Visual status classification for a power grid badge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum PowerBadgeStatus {
    /// Demand is fully met (`satisfaction >= 1.0`).
    Satisfied,
    /// Demand exceeds supply (`0.0 < satisfaction < 1.0`).
    Brownout(u8),
    /// Connected to load with zero power (`satisfaction == 0.0` and `demand > 0.0`).
    NoPower,
    /// Zero demand and zero supply (`0 W` idle).
    Idle,
}

/// Pre-formatted summary backing [`draw_power_badge`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub struct PowerBadgeSummary {
    /// Classification used for badge colors.
    pub status: PowerBadgeStatus,
    /// Primary badge status text (`"100%"`, `"62%"`, `"NO POWER"`, or `"0 W"`).
    pub status_text: String,
    /// Compact supply/demand wattage readout (`"400 W / 250 W"` or `"1.5 kW / 2.0 kW"`).
    pub watts_text: String,
}

/// Classifies `(supply_watts, demand_watts, satisfaction)` into a [`PowerBadgeSummary`].
#[must_use]
#[allow(dead_code)]
pub fn classify_power_badge(
    supply_watts: f32,
    demand_watts: f32,
    satisfaction: f32,
) -> PowerBadgeSummary {
    let supply = if supply_watts.is_finite() {
        supply_watts.max(0.0)
    } else {
        0.0
    };
    let demand = if demand_watts.is_finite() {
        demand_watts.max(0.0)
    } else {
        0.0
    };
    let sat = if satisfaction.is_finite() {
        satisfaction.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let (status, status_text) = if demand > 0.0 && sat <= 0.0 {
        (PowerBadgeStatus::NoPower, "NO POWER".to_owned())
    } else if demand > 0.0 && sat < 0.995 {
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let pct = (sat * 100.0).round().clamp(1.0, 99.0) as u8;
        (PowerBadgeStatus::Brownout(pct), format!("{pct}%"))
    } else if sat >= 0.995 || supply > 0.0 {
        (PowerBadgeStatus::Satisfied, "100%".to_owned())
    } else {
        (PowerBadgeStatus::Idle, "0 W".to_owned())
    };

    let watts_text = format!("{} / {}", format_watts(supply), format_watts(demand));
    PowerBadgeSummary {
        status,
        status_text,
        watts_text,
    }
}

/// Renders a compact glassmorphic power grid status badge showing green `100%` when
/// satisfied, amber percentage during brownouts, and red `NO POWER` when unpowered.
#[allow(dead_code)]
pub fn draw_power_badge(
    ui: &mut egui::Ui,
    supply_watts: f32,
    demand_watts: f32,
    satisfaction: f32,
) -> egui::Response {
    let summary = classify_power_badge(supply_watts, demand_watts, satisfaction);
    let (fill, stroke, text_color) = match summary.status {
        PowerBadgeStatus::Satisfied => (
            translucent(28, 96, 58, 150),
            translucent(98, 218, 146, 130),
            Color32::from_rgb(138, 240, 174),
        ),
        PowerBadgeStatus::Brownout(_) => (
            translucent(118, 82, 22, 160),
            translucent(245, 190, 82, 140),
            Color32::from_rgb(255, 206, 102),
        ),
        PowerBadgeStatus::NoPower => (
            translucent(116, 32, 36, 170),
            translucent(242, 98, 98, 150),
            Color32::from_rgb(255, 128, 128),
        ),
        PowerBadgeStatus::Idle => (
            translucent(28, 36, 48, 165),
            translucent(160, 184, 208, 60),
            Color32::from_rgb(176, 192, 210),
        ),
    };

    let frame = egui::Frame {
        fill,
        stroke: Stroke::new(1.0_f32, stroke),
        corner_radius: CornerRadius::same(5),
        inner_margin: Margin::symmetric(8, 3),
        ..Default::default()
    };

    let inner = frame.show(ui, |ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.horizontal(|ui| {
            draw_lightning_icon(ui, text_color);
            ui.label(
                RichText::new(&summary.status_text)
                    .font(FontId::monospace(11.5))
                    .strong()
                    .color(text_color),
            );
            ui.label(
                RichText::new(&summary.watts_text)
                    .font(FontId::monospace(10.5))
                    .color(Color32::from_rgb(206, 220, 234)),
            );
        });
    });

    inner.response.on_hover_text(format!(
        "Power Grid: {} (Supply {} / Demand {})",
        summary.status_text,
        format_watts(supply_watts.max(0.0)),
        format_watts(demand_watts.max(0.0)),
    ))
}

fn format_watts(watts: f32) -> String {
    if !watts.is_finite() || watts <= 0.0 {
        return "0 W".to_owned();
    }
    if watts >= 1_000_000.0 {
        format!("{:.2} MW", watts / 1_000_000.0)
    } else if watts >= 1_000.0 {
        format!("{:.1} kW", watts / 1_000.0)
    } else {
        format!("{watts:.0} W")
    }
}

fn draw_lightning_icon(ui: &mut egui::Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(9.0, 12.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let c = rect.center();
    let upper = vec![
        Pos2::new(c.x + 1.5, c.y - 5.2),
        Pos2::new(c.x - 3.0, c.y + 0.4),
        Pos2::new(c.x + 0.2, c.y + 0.4),
    ];
    let lower = vec![
        Pos2::new(c.x - 1.5, c.y + 5.2),
        Pos2::new(c.x + 3.0, c.y - 0.4),
        Pos2::new(c.x - 0.2, c.y - 0.4),
    ];
    painter.add(Shape::convex_polygon(upper, color, Stroke::NONE));
    painter.add(Shape::convex_polygon(lower, color, Stroke::NONE));
}

#[cfg(test)]
mod tests {
    use super::{PowerBadgeStatus, classify_power_badge, draw_power_badge};

    #[test]
    fn classifies_satisfied_brownout_and_no_power_states() {
        let ok = classify_power_badge(500.0, 250.0, 1.0);
        assert_eq!(ok.status, PowerBadgeStatus::Satisfied);
        assert_eq!(ok.status_text, "100%");
        assert_eq!(ok.watts_text, "500 W / 250 W");

        let brownout = classify_power_badge(1250.0, 2000.0, 0.625);
        assert_eq!(brownout.status, PowerBadgeStatus::Brownout(63));
        assert_eq!(brownout.status_text, "63%");
        assert_eq!(brownout.watts_text, "1.2 kW / 2.0 kW");

        let down = classify_power_badge(0.0, 400.0, 0.0);
        assert_eq!(down.status, PowerBadgeStatus::NoPower);
        assert_eq!(down.status_text, "NO POWER");

        let idle = classify_power_badge(0.0, 0.0, 0.0);
        assert_eq!(idle.status, PowerBadgeStatus::Idle);
        assert_eq!(idle.status_text, "0 W");
    }

    #[test]
    fn renders_power_badge_in_egui_without_panicking() {
        let ctx = egui::Context::default();
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                draw_power_badge(ui, 800.0, 400.0, 1.0);
                draw_power_badge(ui, 200.0, 400.0, 0.5);
                draw_power_badge(ui, 0.0, 400.0, 0.0);
            });
        });
    }
}
