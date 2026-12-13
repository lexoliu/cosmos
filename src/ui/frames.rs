use crate::ui::visuals::translucent;
use egui::{Color32, CornerRadius, Margin, RichText, Shadow, Stroke};

const HUD_SHADOW: Shadow = Shadow {
    offset: [0, 3],
    blur: 12,
    spread: 0,
    color: translucent(0, 0, 0, 110),
};

pub fn chrome_panel_frame() -> egui::Frame {
    egui::Frame {
        fill: translucent(12, 16, 24, 210),
        stroke: Stroke::new(1.0_f32, translucent(180, 214, 240, 42)),
        corner_radius: CornerRadius::same(8),
        inner_margin: Margin::same(8),
        shadow: HUD_SHADOW,
        ..Default::default()
    }
}

pub fn compact_panel_frame() -> egui::Frame {
    egui::Frame {
        fill: translucent(11, 15, 22, 198),
        stroke: Stroke::new(1.0_f32, translucent(180, 214, 240, 38)),
        corner_radius: CornerRadius::same(8),
        inner_margin: Margin::symmetric(12, 8),
        shadow: HUD_SHADOW,
        ..Default::default()
    }
}

pub fn hud_chip_frame(emphasis: bool) -> egui::Frame {
    let (fill, stroke) = if emphasis {
        (
            translucent(52, 126, 186, 128),
            translucent(136, 206, 255, 130),
        )
    } else {
        (translucent(26, 34, 46, 180), translucent(180, 214, 240, 40))
    };
    egui::Frame {
        fill,
        stroke: Stroke::new(1.0_f32, stroke),
        corner_radius: CornerRadius::same(5),
        inner_margin: Margin::symmetric(8, 3),
        ..Default::default()
    }
}

pub fn draw_hud_chip(ui: &mut egui::Ui, text: &str, emphasis: bool) {
    hud_chip_frame(emphasis).show(ui, |ui| {
        let label = RichText::new(text).color(if emphasis {
            Color32::from_rgb(235, 246, 255)
        } else {
            Color32::from_rgb(212, 222, 234)
        });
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
