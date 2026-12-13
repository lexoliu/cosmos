use egui::{Color32, Pos2, Rect, RichText, Stroke, Vec2};

use crate::interaction::QuickbarSlotViewModel;

/// Width of one slot's column, in points.
pub const SLOT_WIDTH: f32 = 44.0;

/// Draws one quickbar slot with item/equipment icon, stack count, and durability bar.
pub fn draw_quickbar_slot(ui: &mut egui::Ui, slot: &QuickbarSlotViewModel) -> egui::Response {
    let hover_text = if slot.count == 0 {
        slot.label.clone()
    } else {
        format!("{} x{}", slot.label, slot.count)
    };
    let column_height = ui.spacing().item_spacing.y.mul_add(2.0, 32.0 + 12.0 + 10.0);
    ui.allocate_ui_with_layout(
        egui::vec2(SLOT_WIDTH, column_height),
        egui::Layout::top_down(egui::Align::Center),
        |ui| {
            let response = ui.add_sized(
                [SLOT_WIDTH, 32.0],
                egui::Button::new("").selected(slot.selected),
            );
            draw_slot_contents(ui.painter(), response.rect, slot);
            let response = response.on_hover_text(hover_text);
            if slot.count == 0 {
                ui.add_sized(
                    [SLOT_WIDTH, 12.0],
                    egui::Label::new(RichText::new(" ").small()),
                );
            } else {
                ui.add_sized(
                    [SLOT_WIDTH, 12.0],
                    egui::Label::new(RichText::new(format!("x{}", slot.count)).small()),
                );
            }
            if let Some(durability_percent) = slot.durability_percent {
                ui.add(
                    egui::ProgressBar::new(f32::from(durability_percent) / 100.0)
                        .desired_width(SLOT_WIDTH),
                );
            } else {
                ui.add_space(10.0);
            }
            response
        },
    )
    .inner
}

fn draw_slot_contents(painter: &egui::Painter, rect: Rect, slot: &QuickbarSlotViewModel) {
    // Slot index badge in top-left corner.
    painter.text(
        rect.left_top() + Vec2::new(3.0, 1.0),
        egui::Align2::LEFT_TOP,
        (slot.index + 1).to_string(),
        egui::FontId::monospace(9.5),
        Color32::from_gray(180),
    );
    if slot.count == 0 {
        return;
    }

    let icon_center = rect.center() + Vec2::new(2.0, 2.0);
    let color = item_icon_color(&slot.item_id);
    if slot.item_id.contains("pickaxe") {
        // Pickaxe silhouette.
        painter.line_segment(
            [
                icon_center + Vec2::new(-6.0, 6.0),
                icon_center + Vec2::new(5.0, -5.0),
            ],
            Stroke::new(2.0_f32, Color32::from_rgb(160, 115, 70)),
        );
        painter.line_segment(
            [
                icon_center + Vec2::new(-2.0, -7.0),
                icon_center + Vec2::new(7.0, 2.0),
            ],
            Stroke::new(2.5_f32, color),
        );
    } else if slot.item_id.contains("chip") || slot.item_id == "signal_probe" {
        // Circuit / probe icon.
        let chip_rect = Rect::from_center_size(icon_center, Vec2::splat(13.0));
        painter.rect_filled(chip_rect, 2.0, color);
        painter.rect_stroke(
            chip_rect,
            2.0,
            Stroke::new(1.0_f32, Color32::from_rgb(230, 240, 255)),
            egui::StrokeKind::Inside,
        );
        painter.circle_filled(icon_center, 2.0, Color32::from_rgb(255, 220, 110));
    } else if slot.item_id.contains("backpack") {
        // Equipment backpack icon.
        let pack_rect = Rect::from_center_size(icon_center, Vec2::new(12.0, 14.0));
        painter.rect_filled(pack_rect, 3.0, color);
        painter.rect_stroke(
            pack_rect,
            3.0,
            Stroke::new(1.0_f32, Color32::from_gray(235)),
            egui::StrokeKind::Inside,
        );
    } else if slot.item_id.contains("ration") {
        // Ration circle.
        painter.circle_filled(icon_center, 6.0, color);
    } else {
        // Voxel cube glyph.
        let box_rect = Rect::from_center_size(icon_center, Vec2::splat(13.0));
        painter.rect_filled(box_rect, 2.0, color);
        painter.line_segment(
            [
                Pos2::new(box_rect.left(), box_rect.top()),
                Pos2::new(box_rect.right(), box_rect.top()),
            ],
            Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 110)),
        );
    }
}

fn item_icon_color(item_id: &str) -> Color32 {
    if item_id.contains("iron") {
        Color32::from_rgb(168, 176, 186)
    } else if item_id.contains("stone") {
        Color32::from_rgb(128, 134, 142)
    } else if item_id.contains("dirt") {
        Color32::from_rgb(138, 96, 60)
    } else if item_id.contains("wood") {
        Color32::from_rgb(164, 112, 64)
    } else if item_id.contains("water") {
        Color32::from_rgb(76, 154, 232)
    } else if item_id.contains("furnace") || item_id.contains("coal") {
        Color32::from_rgb(96, 86, 84)
    } else if item_id.contains("signal_probe") {
        Color32::from_rgb(64, 165, 215)
    } else if item_id.contains("chip") {
        Color32::from_rgb(70, 175, 135)
    } else if item_id.contains("ration") {
        Color32::from_rgb(218, 86, 108)
    } else if item_id.contains("backpack") {
        Color32::from_rgb(186, 144, 84)
    } else {
        Color32::from_rgb(148, 162, 182)
    }
}
