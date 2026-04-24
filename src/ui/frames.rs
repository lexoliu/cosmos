use egui::{Color32, RichText};

pub fn chrome_panel_frame() -> egui::Frame {
    egui::Frame {
        fill: Color32::from_rgba_premultiplied(18, 22, 28, 136),
        stroke: egui::Stroke::new(1.0, Color32::from_rgba_premultiplied(255, 255, 255, 24)),
        inner_margin: egui::Margin::same(6),
        ..Default::default()
    }
}

pub fn compact_panel_frame() -> egui::Frame {
    egui::Frame {
        fill: Color32::from_rgba_premultiplied(14, 18, 24, 110),
        stroke: egui::Stroke::new(1.0, Color32::from_rgba_premultiplied(255, 255, 255, 18)),
        inner_margin: egui::Margin::symmetric(10, 6),
        ..Default::default()
    }
}

pub fn hud_chip_frame(emphasis: bool) -> egui::Frame {
    let (fill, stroke) = if emphasis {
        (
            Color32::from_rgba_premultiplied(102, 165, 214, 62),
            Color32::from_rgba_premultiplied(160, 214, 255, 72),
        )
    } else {
        (
            Color32::from_rgba_premultiplied(255, 255, 255, 22),
            Color32::from_rgba_premultiplied(255, 255, 255, 18),
        )
    };
    egui::Frame {
        fill,
        stroke: egui::Stroke::new(1.0, stroke),
        inner_margin: egui::Margin::symmetric(8, 4),
        ..Default::default()
    }
}

pub fn draw_hud_chip(ui: &mut egui::Ui, text: &str, emphasis: bool) {
    hud_chip_frame(emphasis).show(ui, |ui| {
        let label = RichText::new(text);
        if emphasis {
            ui.small(label.strong());
        } else {
            ui.small(label);
        }
    });
}

pub fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_premultiplied(color.r(), color.g(), color.b(), alpha)
}
