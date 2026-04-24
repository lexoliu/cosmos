use egui::RichText;

use crate::interaction::QuickbarSlotViewModel;

pub fn draw_quickbar_slot(ui: &mut egui::Ui, slot: &QuickbarSlotViewModel) -> egui::Response {
    let hover_text = if slot.count == 0 {
        slot.label.clone()
    } else {
        format!("{} x{}", slot.label, slot.count)
    };
    ui.vertical_centered(|ui| {
        let response = ui.add_sized(
            [44.0, 24.0],
            egui::Button::new(RichText::new((slot.index + 1).to_string()).strong())
                .selected(slot.selected),
        );
        let response = response.on_hover_text(hover_text);
        if slot.count == 0 {
            ui.add_sized([44.0, 12.0], egui::Label::new(RichText::new(" ").small()));
        } else {
            ui.add_sized(
                [44.0, 12.0],
                egui::Label::new(RichText::new(format!("x{}", slot.count)).small()),
            );
        }
        if let Some(durability_percent) = slot.durability_percent {
            ui.add(
                egui::ProgressBar::new(f32::from(durability_percent) / 100.0).desired_width(44.0),
            );
        } else {
            ui.add_space(12.0);
        }
        response
    })
    .inner
}
