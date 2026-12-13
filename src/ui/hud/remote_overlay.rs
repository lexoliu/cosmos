use egui::Align2;

use crate::i18n::Localizer;
use crate::loading::{LoadingPhase, LoadingState};
use crate::menu_view::LoadingViewModel;
use crate::ui::loading::draw_orbital_spinner;

/// Draws the in-game remote connection/sync overlay.
pub fn draw_remote_loading_overlay(
    ctx: &egui::Context,
    phase: LoadingPhase,
    localizer: &Localizer,
) {
    let overlay_state = LoadingState::with_total(phase, 1);
    let model = LoadingViewModel::from_state(&overlay_state, localizer);
    egui::Area::new("in_game_remote_loading".into())
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            egui::Frame::window(ui.style()).show(ui, |ui| {
                ui.set_min_width(320.0);
                ui.vertical_centered(|ui| {
                    ui.heading(model.title);
                    ui.add_space(8.0);
                    draw_orbital_spinner(ui, 16.0, model.pulse_phase);
                    ui.add_space(8.0);
                    ui.label(model.label);
                    ui.label(model.progress_text);
                    ui.add(
                        egui::ProgressBar::new(model.progress_fraction)
                            .show_percentage()
                            .desired_width(260.0),
                    );
                });
            });
        });
}
