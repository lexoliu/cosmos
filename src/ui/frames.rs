use crate::ui::visuals::translucent;
use egui::{Color32, RichText};

pub fn chrome_panel_frame() -> egui::Frame {
    egui::Frame {
        fill: translucent(18, 22, 28, 136),
        stroke: egui::Stroke::new(1.0_f32, translucent(255, 255, 255, 24)),
        inner_margin: egui::Margin::same(6),
        ..Default::default()
    }
}

pub fn compact_panel_frame() -> egui::Frame {
    egui::Frame {
        fill: translucent(14, 18, 24, 110),
        stroke: egui::Stroke::new(1.0_f32, translucent(255, 255, 255, 18)),
        inner_margin: egui::Margin::symmetric(10, 6),
        ..Default::default()
    }
}

pub fn hud_chip_frame(emphasis: bool) -> egui::Frame {
    let (fill, stroke) = if emphasis {
        (
            translucent(102, 165, 214, 62),
            translucent(160, 214, 255, 72),
        )
    } else {
        (
            translucent(255, 255, 255, 22),
            translucent(255, 255, 255, 18),
        )
    };
    egui::Frame {
        fill,
        stroke: egui::Stroke::new(1.0_f32, stroke),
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

pub const fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    translucent(color.r(), color.g(), color.b(), alpha)
}
