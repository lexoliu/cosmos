use std::f32::consts::TAU;

use egui::{Color32, Pos2, Stroke, Vec2};

use crate::i18n::Localizer;
use crate::loading::LoadingState;
use crate::menu_view::LoadingViewModel;
use crate::ui::visuals::{accent_color, menu_backdrop_frame, translucent};

/// Draws a smooth compute-style orbital arc spinner using `egui::Painter`.
pub fn draw_orbital_spinner(ui: &mut egui::Ui, radius: f32, pulse_phase: f32) {
    let diameter = radius.mul_add(2.0, 8.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(diameter), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let center = rect.center();
    #[expect(clippy::cast_possible_truncation)]
    let time = ui.ctx().input(|input| input.time as f32);
    let base_angle = time.mul_add(2.8, pulse_phase);

    painter.circle_stroke(
        center,
        radius,
        Stroke::new(2.0_f32, translucent(255, 255, 255, 28)),
    );

    draw_arc(
        &painter,
        center,
        radius,
        base_angle,
        TAU.mul_add(0.34, base_angle),
        3.0,
        accent_color(),
    );
    draw_arc(
        &painter,
        center,
        radius * 0.66,
        -base_angle * 1.4,
        TAU.mul_add(0.28, -base_angle * 1.4),
        2.0,
        translucent(160, 214, 255, 210),
    );
    ui.ctx().request_repaint();
}

fn draw_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start_angle: f32,
    end_angle: f32,
    width: f32,
    color: Color32,
) {
    const SEGMENTS: u8 = 20;
    let points = (0..=SEGMENTS)
        .map(|step| {
            let t = f32::from(step) / f32::from(SEGMENTS);
            let angle = (end_angle - start_angle).mul_add(t, start_angle);
            Pos2::new(
                angle.cos().mul_add(radius, center.x),
                angle.sin().mul_add(radius, center.y),
            )
        })
        .collect::<Vec<_>>();
    painter.add(egui::Shape::line(points, Stroke::new(width, color)));
}

/// Renders the full-screen loading shell over the compute presenter backdrop.
pub fn draw_loading(ctx: &egui::Context, state: &LoadingState, localizer: &Localizer) {
    let model = LoadingViewModel::from_state(state, localizer);
    egui::CentralPanel::default()
        .frame(menu_backdrop_frame())
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(80.0);
                ui.heading(model.title);
                ui.add_space(12.0);
                draw_orbital_spinner(ui, 22.0, model.pulse_phase);
                ui.add_space(12.0);
                ui.label(model.label);
                ui.label(model.progress_text);
                ui.add(
                    egui::ProgressBar::new(model.progress_fraction)
                        .show_percentage()
                        .desired_width(320.0),
                );
            });
        });
}
