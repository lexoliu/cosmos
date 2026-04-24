use egui::Align2;

use crate::ui::frames::compact_panel_frame;

pub fn draw_host_button(
    ctx: &egui::Context,
    start_host_label: &str,
    host_port_label: &str,
    host_port: u16,
) -> bool {
    let mut open_host = false;
    egui::Area::new("host_session_button".into())
        .anchor(Align2::RIGHT_BOTTOM, [-16.0, -16.0])
        .show(ctx, |ui| {
            compact_panel_frame().show(ui, |ui| {
                let response = ui.small_button(start_host_label);
                let response = response.on_hover_text(format!("{host_port_label} {host_port}"));
                if response.clicked() {
                    open_host = true;
                }
            });
        });
    open_host
}
