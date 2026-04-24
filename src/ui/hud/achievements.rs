use egui::Align2;

use crate::interaction::AchievementMenuViewModel;

pub fn draw_achievements(
    ctx: &egui::Context,
    title: &str,
    achievements: &AchievementMenuViewModel,
    roster_visible: bool,
) {
    let vertical_offset = if roster_visible { 348.0 } else { 96.0 };
    egui::Window::new(title.to_owned())
        .default_width(320.0)
        .default_height(420.0)
        .anchor(Align2::RIGHT_TOP, [-16.0, vertical_offset])
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                for entry in &achievements.entries {
                    let indent = "  ".repeat(entry.depth);
                    let prefix = if entry.unlocked { "[x]" } else { "[ ]" };
                    ui.small(format!(
                        "{}{} {} {}/{}",
                        indent, prefix, entry.name, entry.progress, entry.target
                    ));
                    if entry.revealed {
                        ui.small(format!("{}{}", indent, entry.description));
                    }
                    ui.add_space(4.0);
                }
            });
        });
}
