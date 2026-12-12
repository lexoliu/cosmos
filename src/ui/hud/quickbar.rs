use egui::RichText;

use crate::interaction::QuickbarSlotViewModel;

/// Width of one slot's column, in points. The button, the count readout and
/// the durability bar are all laid out to this, so it is the only number the
/// cluster's own width has to be computed from.
pub const SLOT_WIDTH: f32 = 44.0;

pub fn draw_quickbar_slot(ui: &mut egui::Ui, slot: &QuickbarSlotViewModel) -> egui::Response {
    let hover_text = if slot.count == 0 {
        slot.label.clone()
    } else {
        format!("{} x{}", slot.label, slot.count)
    };
    // A sized sub-region per slot rather than `vertical_centered`, which offers
    // its content the whole remaining row and leaves each slot measuring far
    // more than the 44 points it draws -- nine of them came to 647 points
    // against a cluster the rest of the HUD positioned as 468 wide.
    let column_height = 24.0 + 12.0 + 12.0 + ui.spacing().item_spacing.y * 2.0;
    ui.allocate_ui_with_layout(
        egui::vec2(SLOT_WIDTH, column_height),
        egui::Layout::top_down(egui::Align::Center),
        |ui| {
            let response = ui.add_sized(
                [SLOT_WIDTH, 24.0],
                egui::Button::new(RichText::new((slot.index + 1).to_string()).strong())
                    .selected(slot.selected),
            );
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
                ui.add_space(12.0);
            }
            response
        },
    )
    .inner
}
