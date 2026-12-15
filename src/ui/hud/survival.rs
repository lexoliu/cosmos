use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Shape, Stroke, Vec2};

use crate::interaction::{BodyPartViewModel, SurvivalHazardBand, SurvivalHudViewModel};
use crate::ui::frames::compact_panel_frame;
use crate::ui::hud::bottom_cluster;
use crate::ui::visuals::translucent;

/// Number of discrete icons per Minecraft-style status row (each unit = 10%, half = 5%).
const ICON_COUNT: usize = 10;
/// Size of each status icon (heart, hunger, oxygen bubble) in points.
const ICON_SIZE: f32 = 15.0;
/// Horizontal gap between icons in a row.
const ICON_GAP: f32 = 3.0;
/// Vertical height of the primary health/hunger row.
const PRIMARY_ROW_HEIGHT: f32 = 18.0;
/// Vertical height of the contextual oxygen/hazard/injury row when active.
const CONTEXTUAL_ROW_HEIGHT: f32 = 20.0;
/// Vertical gap between the contextual row and primary row.
const ROW_GAP: f32 = 4.0;
/// Gap between the top of the hotbar frame and the bottom of the survival strip.
const HOTBAR_CLEARANCE: f32 = 8.0;

/// Summary of which contextual survival indicators are currently non-nominal and
/// should surface above the primary health/hunger row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(clippy::struct_excessive_bools)]
pub struct ContextualStatusFlags {
    /// Oxygen is below 100% or in a warning/critical band.
    pub show_oxygen: bool,
    /// Body temperature has left the safe band.
    pub show_temperature: bool,
    /// Radiation exposure is non-zero or outside the safe band.
    pub show_radiation: bool,
    /// At least one anatomical body part is injured (`< 100%`).
    pub show_injuries: bool,
}

impl ContextualStatusFlags {
    /// Evaluates which smart contextual indicators should be visible for `hud`.
    #[must_use]
    pub fn from_hud(hud: &SurvivalHudViewModel) -> Self {
        if !hud.show_survival_vitals() {
            return Self {
                show_oxygen: false,
                show_temperature: false,
                show_radiation: false,
                show_injuries: false,
            };
        }
        let body = &hud.body_silhouette;
        let show_injuries = [
            &body.head,
            &body.torso,
            &body.left_arm,
            &body.right_arm,
            &body.left_leg,
            &body.right_leg,
        ]
        .into_iter()
        .any(|part| part.health_value < 100);

        Self {
            show_oxygen: hud.oxygen_value < 100
                || !matches!(hud.oxygen_band, SurvivalHazardBand::Safe),
            show_temperature: !matches!(hud.body_temperature_band, SurvivalHazardBand::Safe),
            show_radiation: hud.radiation_value > 0
                || !matches!(hud.radiation_band, SurvivalHazardBand::Safe),
            show_injuries,
        }
    }

    /// Returns true if any contextual indicator row needs to be drawn above Health/Hunger.
    #[must_use]
    pub const fn any_active(self) -> bool {
        self.show_oxygen || self.show_temperature || self.show_radiation || self.show_injuries
    }
}

/// Height occupied by the above-hotbar survival strip, used to position the
/// selected-item label cleanly above it.
#[must_use]
pub fn survival_strip_height(hud: &SurvivalHudViewModel) -> f32 {
    if !hud.show_survival_vitals() {
        return 0.0;
    }
    if ContextualStatusFlags::from_hud(hud).any_active() {
        PRIMARY_ROW_HEIGHT + ROW_GAP + CONTEXTUAL_ROW_HEIGHT
    } else {
        PRIMARY_ROW_HEIGHT
    }
}

/// Draws the Minecraft-style smart survival status strip directly above the
/// bottom-center hotbar (and optional top-left coordinates when enabled).
pub fn draw_survival_cluster(
    ctx: &egui::Context,
    hud: &SurvivalHudViewModel,
    frame_index: u32,
    quickbar_bottom_offset: f32,
) {
    if hud.show_survival_vitals() {
        let strip_width = bottom_cluster::quickbar_cluster_width(hud.quickbar.len());
        let strip_bottom_offset =
            quickbar_bottom_offset - bottom_cluster::quickbar_cluster_height() - HOTBAR_CLEARANCE;
        let flags = ContextualStatusFlags::from_hud(hud);

        egui::Area::new("survival_cluster".into())
            .anchor(Align2::CENTER_BOTTOM, [0.0, strip_bottom_offset])
            .show(ctx, |ui| {
                ui.set_min_width(strip_width);
                ui.set_max_width(strip_width);
                ui.spacing_mut().item_spacing = Vec2::new(6.0, ROW_GAP);

                if flags.any_active() {
                    draw_contextual_row(ui, hud, flags, frame_index, strip_width);
                }
                draw_primary_row(ui, hud, frame_index, strip_width);
            });
    }

    if let Some(coordinates) = &hud.coordinates {
        egui::Area::new("hud_coordinates_pill".into())
            .anchor(Align2::LEFT_TOP, [14.0, 14.0])
            .interactable(false)
            .show(ctx, |ui| {
                compact_panel_frame()
                    .inner_margin(egui::Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(coordinates)
                                .font(FontId::monospace(10.5))
                                .color(Color32::from_rgb(192, 210, 228)),
                        );
                    });
            });
    }
}

fn draw_primary_row(
    ui: &mut egui::Ui,
    hud: &SurvivalHudViewModel,
    frame_index: u32,
    strip_width: f32,
) {
    let row_width = icon_row_width();
    let center_gap = row_width.mul_add(-2.0, strip_width).max(8.0);
    ui.allocate_ui_with_layout(
        Vec2::new(strip_width, PRIMARY_ROW_HEIGHT),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            draw_health_hearts(ui, hud, frame_index);
            ui.add_space(center_gap);
            draw_hunger_icons(ui, hud);
        },
    );
}

fn draw_contextual_row(
    ui: &mut egui::Ui,
    hud: &SurvivalHudViewModel,
    flags: ContextualStatusFlags,
    frame_index: u32,
    strip_width: f32,
) {
    let half_width = (strip_width - 8.0) * 0.5;
    ui.allocate_ui_with_layout(
        Vec2::new(strip_width, CONTEXTUAL_ROW_HEIGHT),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            // Left half: temperature, radiation, and injured body-part badges.
            ui.allocate_ui_with_layout(
                Vec2::new(half_width, CONTEXTUAL_ROW_HEIGHT),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    if flags.show_temperature {
                        let temp_color = temperature_pill_color(hud);
                        draw_status_pill(
                            ui,
                            temp_color,
                            &compact_si_display(&hud.body_temperature_display),
                            &format!(
                                "{}: {}",
                                hud.body_temperature_label, hud.body_temperature_display
                            ),
                        );
                    }
                    if flags.show_radiation {
                        let rad_color =
                            hazard_color(hud.radiation_band, Color32::from_rgb(164, 232, 92));
                        draw_status_pill(
                            ui,
                            rad_color,
                            &compact_si_display(&hud.radiation_display),
                            &format!("{}: {}", hud.radiation_label, hud.radiation_display),
                        );
                    }
                    if flags.show_injuries {
                        draw_injured_limb_pill(ui, hud, frame_index);
                    }
                },
            );

            ui.add_space(8.0);

            // Right half: Minecraft-style oxygen bubbles directly above hunger.
            ui.allocate_ui_with_layout(
                Vec2::new(half_width, CONTEXTUAL_ROW_HEIGHT),
                egui::Layout::right_to_left(egui::Align::Center),
                |ui| {
                    if flags.show_oxygen {
                        draw_oxygen_bubbles(ui, hud, frame_index);
                    }
                },
            );
        },
    );
}

fn draw_status_pill(ui: &mut egui::Ui, accent: Color32, text: &str, hover: &str) {
    let response = egui::Frame {
        fill: translucent(10, 14, 22, 206),
        stroke: Stroke::new(1.0_f32, with_alpha(accent, 145)),
        corner_radius: CornerRadius::same(5),
        inner_margin: egui::Margin::symmetric(6, 2),
        ..Default::default()
    }
    .show(ui, |ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.horizontal(|ui| {
            let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(6.0), egui::Sense::hover());
            ui.painter().circle_filled(dot_rect.center(), 2.8, accent);
            ui.label(
                RichText::new(text)
                    .font(FontId::monospace(10.0))
                    .strong()
                    .color(accent),
            );
        });
    })
    .response;
    response.on_hover_text(hover);
}

fn draw_injured_limb_pill(ui: &mut egui::Ui, hud: &SurvivalHudViewModel, frame_index: u32) {
    let body = &hud.body_silhouette;
    let parts = [
        &body.head,
        &body.torso,
        &body.left_arm,
        &body.right_arm,
        &body.left_leg,
        &body.right_leg,
    ];
    let Some(worst) = parts
        .iter()
        .copied()
        .filter(|part| part.health_value < 100)
        .min_by_key(|part| part.health_value)
    else {
        return;
    };
    let injured_count = parts.iter().filter(|part| part.health_value < 100).count();
    let color = body_part_display_color(worst.health_value, frame_index);
    let label = if injured_count > 1 {
        format!(
            "{} {}% (+{})",
            short_part_name(worst),
            worst.health_value,
            injured_count - 1
        )
    } else {
        format!("{} {}%", short_part_name(worst), worst.health_value)
    };
    let hover = parts
        .iter()
        .filter(|part| part.health_value < 100)
        .map(|part| format!("{}: {}%", part.label, part.health_value))
        .collect::<Vec<_>>()
        .join("\n");
    draw_status_pill(ui, color, &label, &hover);
}

fn short_part_name(part: &BodyPartViewModel) -> &str {
    let trimmed = part.label.trim();
    if let Some(rest) = trimmed.strip_prefix("Left ") {
        return rest;
    }
    if let Some(rest) = trimmed.strip_prefix("Right ") {
        return rest;
    }
    trimmed
}

fn icon_row_width() -> f32 {
    #[expect(clippy::cast_precision_loss)]
    let count = ICON_COUNT as f32;
    (count - 1.0).mul_add(ICON_GAP, count * ICON_SIZE)
}

fn draw_health_hearts(ui: &mut egui::Ui, hud: &SurvivalHudViewModel, frame_index: u32) {
    let total_width = icon_row_width();
    let (rect, response) = ui.allocate_exact_size(
        Vec2::new(total_width, ICON_SIZE + 2.0),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    let half_units = value_to_half_units(hud.health_value);
    let fill_color = health_color(hud.health_band, frame_index);
    let empty_fill = translucent(14, 18, 26, 172);
    let outline = Stroke::new(1.25_f32, translucent(8, 10, 14, 235));

    for i in 0..ICON_COUNT {
        #[expect(clippy::cast_precision_loss)]
        let x = (i as f32).mul_add(ICON_SIZE + ICON_GAP, rect.left());
        // Subtle low-health heartbeat jitter like Minecraft when critical.
        let jitter_y = if matches!(hud.health_band, SurvivalHazardBand::Critical)
            && ((frame_index / 4) as usize + i).is_multiple_of(3)
        {
            -1.0
        } else {
            0.0
        };
        let slot = Rect::from_min_size(
            Pos2::new(x, rect.top() + 1.0 + jitter_y),
            Vec2::splat(ICON_SIZE),
        );
        let fill_level = half_units.saturating_sub(i * 2).min(2);
        paint_heart(&painter, slot, fill_level, fill_color, empty_fill, outline);
    }

    response.on_hover_text(format!("{}: {}", hud.health_label, hud.health_display));
}

fn draw_hunger_icons(ui: &mut egui::Ui, hud: &SurvivalHudViewModel) {
    let total_width = icon_row_width();
    let (rect, response) = ui.allocate_exact_size(
        Vec2::new(total_width, ICON_SIZE + 2.0),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    let half_units = value_to_half_units(hud.hunger_value);
    let fill_color = hazard_color(hud.hunger_band, Color32::from_rgb(236, 158, 62));
    let empty_fill = translucent(14, 18, 26, 172);
    let outline = Stroke::new(1.25_f32, translucent(8, 10, 14, 235));

    // Right-to-left fill (depletes from the inner edge toward the right, like Minecraft).
    for i in 0..ICON_COUNT {
        let from_right = ICON_COUNT - 1 - i;
        #[expect(clippy::cast_precision_loss)]
        let x = (from_right as f32).mul_add(ICON_SIZE + ICON_GAP, rect.left());
        let slot = Rect::from_min_size(Pos2::new(x, rect.top() + 1.0), Vec2::splat(ICON_SIZE));
        let fill_level = half_units.saturating_sub(i * 2).min(2);
        paint_food_icon(&painter, slot, fill_level, fill_color, empty_fill, outline);
    }

    response.on_hover_text(format!("{}: {}", hud.hunger_label, hud.hunger_display));
}

fn draw_oxygen_bubbles(ui: &mut egui::Ui, hud: &SurvivalHudViewModel, frame_index: u32) {
    let total_width = icon_row_width();
    let (rect, response) = ui.allocate_exact_size(
        Vec2::new(total_width, ICON_SIZE + 2.0),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    let half_units = value_to_half_units(hud.oxygen_value);
    let bubble_color = hazard_color(hud.oxygen_band, Color32::from_rgb(84, 206, 248));
    let outline = Stroke::new(1.2_f32, translucent(8, 14, 22, 225));

    // Right-to-left bubbles directly above hunger, popping as oxygen drops.
    for i in 0..ICON_COUNT {
        let fill_level = half_units.saturating_sub(i * 2).min(2);
        if fill_level == 0 {
            continue;
        }
        let from_right = ICON_COUNT - 1 - i;
        #[expect(clippy::cast_precision_loss)]
        let x = (from_right as f32).mul_add(ICON_SIZE + ICON_GAP, rect.left());
        let bob = if matches!(hud.oxygen_band, SurvivalHazardBand::Critical)
            && ((frame_index / 5) as usize + i).is_multiple_of(2)
        {
            -0.8
        } else {
            0.0
        };
        let center = Pos2::new(ICON_SIZE.mul_add(0.5, x), rect.center().y + bob);
        let radius = ICON_SIZE * 0.4;
        if fill_level == 2 {
            painter.circle_filled(center, radius, with_alpha(bubble_color, 215));
            painter.circle_stroke(center, radius, outline);
            painter.circle_filled(
                Pos2::new(
                    radius.mul_add(-0.32, center.x),
                    radius.mul_add(-0.32, center.y),
                ),
                radius * 0.28,
                translucent(245, 252, 255, 215),
            );
        } else {
            // Popping half-bubble ring.
            painter.circle_stroke(center, radius * 0.85, Stroke::new(1.4_f32, bubble_color));
            for offset in [(-3.0, -3.0), (3.5, -2.0), (0.0, 3.5)] {
                painter.circle_filled(
                    Pos2::new(center.x + offset.0, center.y + offset.1),
                    1.0,
                    translucent(210, 245, 255, 210),
                );
            }
        }
    }

    response.on_hover_text(format!("{}: {}", hud.oxygen_label, hud.oxygen_display));
}

fn paint_heart(
    painter: &egui::Painter,
    rect: Rect,
    fill_level: usize,
    fill_color: Color32,
    empty_fill: Color32,
    outline: Stroke,
) {
    let w = rect.width();
    let h = rect.height();
    let p = |u: f32, v: f32| Pos2::new(w.mul_add(u, rect.left()), h.mul_add(v, rect.top()));

    // Clean symmetric heart silhouette (10 vertices, crisp at 15x15).
    let pts = vec![
        p(0.50, 0.92),
        p(0.10, 0.52),
        p(0.08, 0.28),
        p(0.24, 0.12),
        p(0.42, 0.16),
        p(0.50, 0.30),
        p(0.58, 0.16),
        p(0.76, 0.12),
        p(0.92, 0.28),
        p(0.90, 0.52),
    ];

    // Drop shadow behind icon for contrast over bright grass/snow/sky.
    let shadow_pts: Vec<Pos2> = pts.iter().map(|pt| Pos2::new(pt.x, pt.y + 1.1)).collect();
    painter.add(Shape::convex_polygon(
        shadow_pts,
        translucent(0, 0, 0, 125),
        Stroke::NONE,
    ));

    // Overlap the centerline slightly on full hearts so polygon anti-aliasing
    // never leaves a vertical seam between the two halves.
    let left_x = if fill_level >= 2 { 0.52 } else { 0.50 };
    let right_x = if fill_level >= 2 { 0.48 } else { 0.50 };
    let left_half = vec![
        p(left_x, 0.92),
        p(0.10, 0.52),
        p(0.08, 0.28),
        p(0.24, 0.12),
        p(0.42, 0.16),
        p(left_x, 0.30),
    ];
    let right_half = vec![
        p(right_x, 0.92),
        p(right_x, 0.30),
        p(0.58, 0.16),
        p(0.76, 0.12),
        p(0.92, 0.28),
        p(0.90, 0.52),
    ];

    let left_color = if fill_level >= 1 {
        fill_color
    } else {
        empty_fill
    };
    let right_color = if fill_level >= 2 {
        fill_color
    } else {
        empty_fill
    };
    painter.add(Shape::convex_polygon(left_half, left_color, Stroke::NONE));
    painter.add(Shape::convex_polygon(right_half, right_color, Stroke::NONE));

    if fill_level >= 1 {
        painter.circle_filled(p(0.28, 0.30), w * 0.09, translucent(255, 255, 255, 130));
    }
    painter.add(Shape::closed_line(pts, outline));
}

fn paint_food_icon(
    painter: &egui::Painter,
    rect: Rect,
    fill_level: usize,
    fill_color: Color32,
    empty_fill: Color32,
    outline: Stroke,
) {
    let w = rect.width();
    let h = rect.height();
    let p = |u: f32, v: f32| Pos2::new(w.mul_add(u, rect.left()), h.mul_add(v, rect.top()));

    // Sleek Minecraft-inspired ration / drumstick silhouette.
    let bone_color = if fill_level >= 1 {
        Color32::from_rgb(232, 224, 206)
    } else {
        translucent(90, 96, 108, 165)
    };
    let meat_fill = match fill_level {
        2 => fill_color,
        1 => Color32::from_rgb(
            u8::midpoint(fill_color.r(), 28),
            u8::midpoint(fill_color.g(), 32),
            u8::midpoint(fill_color.b(), 40),
        ),
        _ => empty_fill,
    };

    // Subtle ground shadow.
    painter.circle_filled(p(0.62, 0.44 + 0.08), w * 0.32, translucent(0, 0, 0, 120));

    // Bone handle (bottom-left to center).
    painter.line_segment(
        [p(0.20, 0.80), p(0.46, 0.56)],
        Stroke::new(3.2_f32, translucent(8, 10, 14, 235)),
    );
    painter.line_segment(
        [p(0.20, 0.80), p(0.46, 0.56)],
        Stroke::new(1.8_f32, bone_color),
    );
    painter.circle_filled(p(0.17, 0.74), w * 0.09, bone_color);
    painter.circle_filled(p(0.26, 0.83), w * 0.09, bone_color);

    // Drumstick bulb (upper-right).
    let bulb_center = p(0.62, 0.40);
    let bulb_radius = w * 0.33;
    painter.circle_filled(bulb_center, bulb_radius, meat_fill);
    if fill_level == 1 {
        // Half-filled: mask the left portion darker so half-hunger reads cleanly.
        let half_mask = Rect::from_min_max(
            Pos2::new(bulb_center.x - bulb_radius, bulb_center.y - bulb_radius),
            Pos2::new(bulb_center.x, bulb_center.y + bulb_radius),
        );
        painter.rect_filled(half_mask, 2.0, translucent(14, 18, 26, 170));
    }
    if fill_level >= 1 {
        painter.circle_filled(p(0.72, 0.30), w * 0.08, translucent(255, 240, 200, 145));
    }
    painter.circle_stroke(bulb_center, bulb_radius, outline);
}

const fn value_to_half_units(value: u16) -> usize {
    let clamped = if value > 100 { 100 } else { value };
    // Ceiling division by 5 so any non-zero health/oxygen shows at least half an icon.
    (clamped as usize).div_ceil(5)
}

fn compact_si_display(display: &str) -> String {
    display.replace(" K", "K").replace(" Sv", "Sv")
}

fn health_color(band: SurvivalHazardBand, frame_index: u32) -> Color32 {
    match band {
        SurvivalHazardBand::Safe => Color32::from_rgb(232, 68, 78),
        SurvivalHazardBand::Warning => Color32::from_rgb(242, 176, 62),
        SurvivalHazardBand::Critical => {
            #[expect(clippy::cast_precision_loss)]
            let pulse = (frame_index as f32 * 0.24).sin().abs();
            let r = scale_channel(245, 0.25_f32.mul_add(pulse, 0.75));
            let g = scale_channel(64, 0.45_f32.mul_add(pulse, 0.55));
            let b = scale_channel(68, 0.45_f32.mul_add(pulse, 0.55));
            Color32::from_rgb(r, g, b)
        }
    }
}

const fn temperature_pill_color(hud: &SurvivalHudViewModel) -> Color32 {
    // Low temperature reads as frost cyan; overheating reads as ember orange/red.
    if hud.body_temperature_value < 50 {
        Color32::from_rgb(104, 212, 255)
    } else {
        hazard_color(hud.body_temperature_band, Color32::from_rgb(246, 146, 74))
    }
}

const fn hazard_color(band: SurvivalHazardBand, safe_color: Color32) -> Color32 {
    match band {
        SurvivalHazardBand::Safe => safe_color,
        SurvivalHazardBand::Warning => Color32::from_rgb(244, 194, 72),
        SurvivalHazardBand::Critical => Color32::from_rgb(240, 82, 82),
    }
}

const fn body_part_color(health_value: u16) -> Color32 {
    match health_value {
        76..=u16::MAX => Color32::from_rgb(86, 214, 138),
        41..=75 => Color32::from_rgb(240, 196, 78),
        1..=40 => Color32::from_rgb(235, 84, 84),
        0 => Color32::from_rgb(96, 102, 114),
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

const fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    translucent(color.r(), color.g(), color.b(), alpha)
}
