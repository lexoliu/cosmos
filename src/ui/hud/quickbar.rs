use egui::{Color32, CornerRadius, FontId, Pos2, Rect, Shape, Stroke, Vec2};

use crate::interaction::QuickbarSlotViewModel;
use crate::ui::visuals::translucent;

/// Width (and height) of one square hotbar slot tile, in points.
pub const SLOT_WIDTH: f32 = 46.0;

/// Visual descriptor for a single inventory or catalog slot tile.
#[derive(Debug, Clone)]
pub struct SlotTileVisual<'a> {
    /// Item registry identifier (`"empty"` when unoccupied).
    pub item_id: &'a str,
    /// Localized display label.
    pub label: &'a str,
    /// Stack quantity (`0` for empty slots).
    pub count: u16,
    /// Optional durability percentage (`0..=100`).
    pub durability_percent: Option<u8>,
    /// Whether the tile is highlighted as active/selected.
    pub selected: bool,
    /// Optional top-left hotkey badge (e.g. `1..=9` for hotbar slots).
    pub hotkey_badge: Option<usize>,
}

/// Draws one custom-painted hotbar slot tile with hotkey badge, 3D isometric
/// voxel / tool icon, overlaid stack count, and sleek inner durability bar.
pub fn draw_quickbar_slot(ui: &mut egui::Ui, slot: &QuickbarSlotViewModel) -> egui::Response {
    draw_slot_tile(
        ui,
        &SlotTileVisual {
            item_id: &slot.item_id,
            label: &slot.label,
            count: slot.count,
            durability_percent: slot.durability_percent,
            selected: slot.selected,
            hotkey_badge: Some(slot.index + 1),
        },
    )
}

/// Draws one reusable inventory / catalog slot tile in the unified Cosmos visual style.
pub fn draw_slot_tile(ui: &mut egui::Ui, slot: &SlotTileVisual<'_>) -> egui::Response {
    let hover_text = if slot.count == 0 {
        slot.label.to_owned()
    } else if let Some(dur) = slot.durability_percent {
        format!("{} ({dur}%)", slot.label)
    } else if slot.count > 1 {
        format!("{} x{}", slot.label, slot.count)
    } else {
        slot.label.to_owned()
    };

    let (rect, response) = ui.allocate_exact_size(Vec2::splat(SLOT_WIDTH), egui::Sense::click());
    let painter = ui.painter_at(rect);

    let (bg_fill, border_stroke) = if slot.selected {
        (
            translucent(38, 84, 128, 200),
            Stroke::new(2.0_f32, Color32::from_rgb(122, 206, 255)),
        )
    } else if response.hovered() {
        (
            translucent(32, 44, 60, 200),
            Stroke::new(1.0_f32, translucent(180, 214, 240, 88)),
        )
    } else {
        (
            translucent(16, 22, 31, 210),
            Stroke::new(1.0_f32, translucent(180, 214, 240, 34)),
        )
    };

    painter.rect_filled(rect, CornerRadius::same(6), bg_fill);
    if slot.selected {
        // Subtle luminous top sheen on the active slot.
        let sheen = Rect::from_min_max(
            Pos2::new(rect.left() + 3.0, rect.top() + 2.0),
            Pos2::new(rect.right() - 3.0, rect.top() + 4.0),
        );
        painter.rect_filled(sheen, 1.0, translucent(180, 232, 255, 110));
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        border_stroke,
        egui::StrokeKind::Inside,
    );

    draw_slot_contents(&painter, rect, slot);
    response.on_hover_text(hover_text)
}

/// Paints an item icon, stack count, and optional durability bar inside `rect`.
pub fn draw_slot_contents(painter: &egui::Painter, rect: Rect, slot: &SlotTileVisual<'_>) {
    if let Some(badge) = slot.hotkey_badge {
        painter.text(
            rect.left_top() + Vec2::new(4.5, 2.5),
            egui::Align2::LEFT_TOP,
            badge.to_string(),
            FontId::monospace(9.5),
            if slot.selected {
                Color32::from_rgb(200, 235, 255)
            } else {
                Color32::from_rgb(142, 160, 180)
            },
        );
    }

    if slot.count == 0 {
        return;
    }

    let icon_center = rect.center() + Vec2::new(0.0, 1.0);
    let base_color = item_icon_color(slot.item_id);

    if slot.item_id.contains("pickaxe") {
        draw_pickaxe_icon(painter, icon_center, base_color);
    } else if slot.item_id == "signal_probe" {
        draw_signal_probe_icon(painter, icon_center, base_color);
    } else if slot.item_id.contains("chip") {
        draw_chip_icon(painter, icon_center, base_color);
    } else if slot.item_id.contains("processor") {
        draw_isometric_cube(painter, icon_center, base_color, CubeStyle::Processor);
    } else if slot.item_id.contains("furnace") {
        draw_isometric_cube(painter, icon_center, base_color, CubeStyle::Furnace);
    } else if slot.item_id.contains("backpack") {
        draw_backpack_icon(painter, icon_center, base_color);
    } else if slot.item_id.contains("ration") {
        draw_ration_icon(painter, icon_center, base_color);
    } else if slot.item_id.contains("robot") {
        draw_robot_icon(painter, icon_center, base_color);
    } else if slot.item_id.contains("water")
        || slot.item_id.contains("lava")
        || slot.item_id.contains("oil")
        || slot.item_id.contains("acid")
    {
        draw_isometric_cube(painter, icon_center, base_color, CubeStyle::Liquid);
    } else if slot.item_id.contains("wood") {
        draw_isometric_cube(painter, icon_center, base_color, CubeStyle::Wood);
    } else {
        draw_isometric_cube(painter, icon_center, base_color, CubeStyle::Solid);
    }

    // Stack count overlaid in bottom-right corner with crisp dark shadow.
    if slot.count > 1 {
        let count_text = slot.count.to_string();
        let pos = rect.right_bottom() + Vec2::new(-4.0, -3.5);
        painter.text(
            pos + Vec2::new(1.0, 1.0),
            egui::Align2::RIGHT_BOTTOM,
            &count_text,
            FontId::monospace(10.5),
            translucent(0, 0, 0, 220),
        );
        painter.text(
            pos,
            egui::Align2::RIGHT_BOTTOM,
            count_text,
            FontId::monospace(10.5),
            Color32::from_rgb(240, 246, 252),
        );
    }

    // Sleek 3px durability bar tucked cleanly inside the bottom edge of tool slots.
    if let Some(durability_percent) = slot.durability_percent {
        let frac = f32::from(durability_percent.min(100)) / 100.0;
        let track = Rect::from_min_max(
            Pos2::new(rect.left() + 5.0, rect.bottom() - 6.0),
            Pos2::new(rect.right() - 5.0, rect.bottom() - 3.0),
        );
        let fill = Rect::from_min_max(
            track.min,
            Pos2::new(track.width().mul_add(frac, track.left()), track.bottom()),
        );
        let bar_color = if durability_percent > 50 {
            Color32::from_rgb(86, 214, 138)
        } else if durability_percent > 25 {
            Color32::from_rgb(240, 192, 74)
        } else {
            Color32::from_rgb(235, 84, 84)
        };
        painter.rect_filled(track, 1.5, translucent(0, 0, 0, 180));
        if fill.width() > 1.0 {
            painter.rect_filled(fill, 1.5, bar_color);
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum CubeStyle {
    Solid,
    Wood,
    Liquid,
    Furnace,
    Processor,
}

fn draw_isometric_cube(painter: &egui::Painter, center: Pos2, base: Color32, style: CubeStyle) {
    let dx = 11.5_f32;
    let dy = 6.2_f32;
    let h = 11.5_f32;

    let top = Pos2::new(center.x, h.mul_add(-0.45, center.y - dy));
    let left_top = Pos2::new(center.x - dx, h.mul_add(-0.45, center.y));
    let right_top = Pos2::new(center.x + dx, h.mul_add(-0.45, center.y));
    let mid = Pos2::new(center.x, h.mul_add(-0.45, center.y + dy));
    let left_bot = Pos2::new(left_top.x, left_top.y + h);
    let right_bot = Pos2::new(right_top.x, right_top.y + h);
    let bot = Pos2::new(mid.x, mid.y + h);

    let top_col = shade_color(base, 1.22);
    let left_col = shade_color(base, 0.92);
    let right_col = shade_color(base, 0.68);
    let outline = Stroke::new(0.8_f32, translucent(8, 12, 18, 180));

    painter.add(Shape::convex_polygon(
        vec![top, right_top, mid, left_top],
        top_col,
        outline,
    ));
    painter.add(Shape::convex_polygon(
        vec![left_top, mid, bot, left_bot],
        left_col,
        outline,
    ));
    painter.add(Shape::convex_polygon(
        vec![mid, right_top, right_bot, bot],
        right_col,
        outline,
    ));

    // Crisp rim highlight along the top inner edges.
    let rim = Stroke::new(1.0_f32, translucent(255, 255, 255, 85));
    painter.line_segment([left_top, mid], rim);
    painter.line_segment([mid, right_top], rim);

    match style {
        CubeStyle::Wood => {
            let grain = Stroke::new(1.0_f32, shade_color(base, 0.55));
            painter.line_segment(
                [
                    Pos2::new(left_top.x + 3.5, left_top.y + 4.5),
                    Pos2::new(mid.x - 2.0, mid.y + 4.5),
                ],
                grain,
            );
            painter.line_segment(
                [
                    Pos2::new(left_top.x + 2.5, left_top.y + 8.0),
                    Pos2::new(mid.x - 3.0, mid.y + 8.0),
                ],
                grain,
            );
        }
        CubeStyle::Liquid => {
            // Specular water wave sheen on top diamond.
            let sheen = Stroke::new(1.3_f32, translucent(220, 245, 255, 190));
            painter.line_segment(
                [
                    Pos2::new(center.x - 5.0, dy.mul_add(0.8, top.y)),
                    Pos2::new(center.x + 4.0, dy.mul_add(1.1, top.y)),
                ],
                sheen,
            );
        }
        CubeStyle::Furnace => {
            let glow = Rect::from_center_size(
                Pos2::new(
                    f32::midpoint(mid.x, right_top.x),
                    (mid.y + right_bot.y) * 0.52,
                ),
                Vec2::new(5.0, 5.0),
            );
            painter.rect_filled(glow, 1.0, Color32::from_rgb(255, 148, 56));
        }
        CubeStyle::Processor => {
            let led = Pos2::new(
                f32::midpoint(mid.x, left_top.x),
                f32::midpoint(mid.y, left_bot.y),
            );
            painter.circle_filled(led, 2.2, Color32::from_rgb(88, 240, 168));
        }
        CubeStyle::Solid => {}
    }
}

fn draw_pickaxe_icon(painter: &egui::Painter, center: Pos2, head_color: Color32) {
    // Wooden handle (diagonal bottom-left to top-right).
    painter.line_segment(
        [center + Vec2::new(-8.5, 9.0), center + Vec2::new(6.0, -5.5)],
        Stroke::new(3.2_f32, Color32::from_rgb(168, 118, 68)),
    );
    painter.line_segment(
        [center + Vec2::new(-8.5, 9.0), center + Vec2::new(6.0, -5.5)],
        Stroke::new(1.0_f32, translucent(255, 224, 180, 90)),
    );
    // Curved metallic double pickaxe head.
    let head = [
        center + Vec2::new(-4.0, -9.5),
        center + Vec2::new(3.5, -7.5),
        center + Vec2::new(8.0, -2.5),
        center + Vec2::new(9.5, 4.0),
    ];
    painter.add(Shape::line(
        head.to_vec(),
        Stroke::new(4.0_f32, shade_color(head_color, 0.72)),
    ));
    painter.add(Shape::line(
        head.to_vec(),
        Stroke::new(2.2_f32, shade_color(head_color, 1.18)),
    ));
}

fn draw_chip_icon(painter: &egui::Painter, center: Pos2, color: Color32) {
    // Gold pins along left & right edges.
    let pin_stroke = Stroke::new(1.5_f32, Color32::from_rgb(235, 198, 92));
    for dy in [-5.0_f32, 0.0, 5.0] {
        painter.line_segment(
            [center + Vec2::new(-10.5, dy), center + Vec2::new(-7.5, dy)],
            pin_stroke,
        );
        painter.line_segment(
            [center + Vec2::new(7.5, dy), center + Vec2::new(10.5, dy)],
            pin_stroke,
        );
    }
    let body = Rect::from_center_size(center, Vec2::splat(16.0));
    painter.rect_filled(body, 2.5, color);
    painter.rect_stroke(
        body,
        2.5,
        Stroke::new(1.0_f32, translucent(225, 245, 255, 160)),
        egui::StrokeKind::Inside,
    );
    let die = Rect::from_center_size(center, Vec2::splat(7.0));
    painter.rect_filled(die, 1.0, shade_color(color, 0.55));
    painter.circle_filled(center, 2.0, Color32::from_rgb(255, 222, 108));
}

fn draw_signal_probe_icon(painter: &egui::Painter, center: Pos2, color: Color32) {
    // Probe antenna + glowing emitter tip + handheld casing.
    painter.line_segment(
        [
            center + Vec2::new(0.0, -2.0),
            center + Vec2::new(0.0, -10.5),
        ],
        Stroke::new(2.0_f32, Color32::from_rgb(196, 212, 228)),
    );
    painter.circle_filled(
        center + Vec2::new(0.0, -10.5),
        2.8,
        Color32::from_rgb(112, 234, 255),
    );
    let body = Rect::from_center_size(center + Vec2::new(0.0, 4.0), Vec2::new(12.0, 14.0));
    painter.rect_filled(body, 3.0, color);
    painter.rect_stroke(
        body,
        3.0,
        Stroke::new(1.0_f32, translucent(225, 245, 255, 160)),
        egui::StrokeKind::Inside,
    );
    let screen = Rect::from_center_size(center + Vec2::new(0.0, 2.0), Vec2::new(7.5, 4.5));
    painter.rect_filled(screen, 1.0, Color32::from_rgb(138, 244, 210));
}

fn draw_backpack_icon(painter: &egui::Painter, center: Pos2, color: Color32) {
    let pack = Rect::from_center_size(center + Vec2::new(0.0, 1.0), Vec2::new(15.0, 17.0));
    painter.rect_filled(pack, 4.0, color);
    painter.rect_stroke(
        pack,
        4.0,
        Stroke::new(1.0_f32, shade_color(color, 0.55)),
        egui::StrokeKind::Inside,
    );
    let flap = Rect::from_min_max(
        Pos2::new(pack.left() + 1.5, pack.top() + 1.5),
        Pos2::new(pack.right() - 1.5, pack.top() + 7.5),
    );
    painter.rect_filled(flap, 2.5, shade_color(color, 1.18));
    painter.circle_filled(
        Pos2::new(pack.center().x, pack.top() + 7.5),
        1.6,
        Color32::from_rgb(236, 214, 140),
    );
}

fn draw_ration_icon(painter: &egui::Painter, center: Pos2, color: Color32) {
    let pack = Rect::from_center_size(center, Vec2::new(16.0, 13.0));
    painter.rect_filled(pack, 3.0, color);
    painter.rect_stroke(
        pack,
        3.0,
        Stroke::new(1.0_f32, translucent(255, 235, 235, 150)),
        egui::StrokeKind::Inside,
    );
    painter.line_segment(
        [center + Vec2::new(-3.5, 0.0), center + Vec2::new(3.5, 0.0)],
        Stroke::new(2.0_f32, Color32::WHITE),
    );
    painter.line_segment(
        [center + Vec2::new(0.0, -3.5), center + Vec2::new(0.0, 3.5)],
        Stroke::new(2.0_f32, Color32::WHITE),
    );
}

fn draw_robot_icon(painter: &egui::Painter, center: Pos2, color: Color32) {
    let head = Rect::from_center_size(center + Vec2::new(0.0, -3.0), Vec2::new(15.0, 11.0));
    painter.rect_filled(head, 3.0, color);
    painter.rect_stroke(
        head,
        3.0,
        Stroke::new(1.0_f32, translucent(220, 240, 255, 150)),
        egui::StrokeKind::Inside,
    );
    painter.circle_filled(
        center + Vec2::new(-3.2, -3.0),
        1.8,
        Color32::from_rgb(108, 240, 255),
    );
    painter.circle_filled(
        center + Vec2::new(3.2, -3.0),
        1.8,
        Color32::from_rgb(108, 240, 255),
    );
    let base = Rect::from_center_size(center + Vec2::new(0.0, 6.5), Vec2::new(11.0, 5.0));
    painter.rect_filled(base, 2.0, shade_color(color, 0.72));
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn shade_color(color: Color32, factor: f32) -> Color32 {
    Color32::from_rgb(
        (f32::from(color.r()) * factor).round().clamp(0.0, 255.0) as u8,
        (f32::from(color.g()) * factor).round().clamp(0.0, 255.0) as u8,
        (f32::from(color.b()) * factor).round().clamp(0.0, 255.0) as u8,
    )
}

fn item_icon_color(item_id: &str) -> Color32 {
    if item_id.contains("iron") || item_id.contains("steel") {
        Color32::from_rgb(174, 184, 196)
    } else if item_id.contains("copper") {
        Color32::from_rgb(208, 134, 96)
    } else if item_id.contains("stone") || item_id.contains("gravel") {
        Color32::from_rgb(138, 146, 156)
    } else if item_id.contains("dirt") || item_id.contains("farmland") {
        Color32::from_rgb(154, 108, 68)
    } else if item_id.contains("clay") {
        Color32::from_rgb(168, 132, 112)
    } else if item_id.contains("wood") {
        Color32::from_rgb(178, 124, 72)
    } else if item_id.contains("water") {
        Color32::from_rgb(66, 158, 238)
    } else if item_id.contains("ice") {
        Color32::from_rgb(158, 212, 242)
    } else if item_id.contains("snow") {
        Color32::from_rgb(232, 240, 248)
    } else if item_id.contains("glass") {
        Color32::from_rgb(204, 228, 234)
    } else if item_id.contains("lava") {
        Color32::from_rgb(242, 112, 42)
    } else if item_id.contains("acid") {
        Color32::from_rgb(142, 218, 64)
    } else if item_id.contains("oil") {
        Color32::from_rgb(56, 52, 48)
    } else if item_id.contains("grass") {
        Color32::from_rgb(92, 178, 86)
    } else if item_id.contains("leaves") {
        Color32::from_rgb(64, 156, 62)
    } else if item_id.contains("fungi") {
        Color32::from_rgb(76, 218, 196)
    } else if item_id.contains("sand") {
        Color32::from_rgb(218, 194, 134)
    } else if item_id.contains("furnace") || item_id.contains("coal") || item_id.contains("ash") {
        Color32::from_rgb(104, 98, 96)
    } else if item_id.contains("processor") {
        Color32::from_rgb(76, 106, 138)
    } else if item_id.contains("signal_probe") {
        Color32::from_rgb(56, 154, 208)
    } else if item_id.contains("chip") {
        Color32::from_rgb(62, 168, 126)
    } else if item_id.contains("ration") || item_id.contains("flesh") {
        Color32::from_rgb(214, 86, 106)
    } else if item_id.contains("bone") {
        Color32::from_rgb(224, 216, 196)
    } else if item_id.contains("scale") || item_id.contains("chitin") {
        Color32::from_rgb(98, 132, 98)
    } else if item_id.contains("backpack") {
        Color32::from_rgb(186, 144, 84)
    } else {
        Color32::from_rgb(148, 164, 186)
    }
}
