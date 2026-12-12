use crate::i18n::Localizer;
use crate::loading::LoadingState;
use crate::menu_view::LoadingViewModel;
use crate::ui::visuals::menu_backdrop_frame;

pub fn draw_loading(ctx: &egui::Context, state: &LoadingState, localizer: &Localizer) {
    let model = LoadingViewModel::from_state(state, localizer);
    egui::CentralPanel::default()
        .frame(menu_backdrop_frame())
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(80.0);
                ui.heading(model.title);
                ui.label(model.label);
                ui.label(model.progress_text);
                ui.add(
                    egui::ProgressBar::new(model.progress_fraction)
                        .text(model.spinner.to_string())
                        .desired_width(320.0),
                );
            });
        });
}
