use egui::RichText;

use crate::interaction::{MachineBufferEntryViewModel, MachinePanelViewModel};
use crate::ui::visuals::game_panel_frame;

pub fn draw_machine_panel(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    machine_panel: &MachinePanelViewModel,
) {
    let mut open = true;
    let mut next_recipe = machine_panel.selected_recipe_id;
    egui::Window::new(machine_panel.title.clone())
        .default_width(360.0)
        .resizable(false)
        .collapsible(false)
        .frame(game_panel_frame())
        .open(&mut open)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "{}: {}",
                    machine_panel.status_label, machine_panel.status_value
                ));
                ui.separator();
                ui.label(format!(
                    "{}: {}%",
                    machine_panel.progress_label, machine_panel.progress_percent
                ));
            });
            ui.horizontal(|ui| {
                crate::ui::hud::power_overlay::draw_power_badge(
                    ui,
                    machine_panel.grid_supply_watts,
                    machine_panel.grid_demand_watts,
                    machine_panel.grid_satisfaction,
                );
                ui.separator();
                ui.label(format!(
                    "{}: {}K",
                    machine_panel.temperature_label, machine_panel.temperature_kelvin
                ));
            });
            if !machine_panel.recipes.is_empty() {
                egui::ComboBox::from_label(&machine_panel.recipe_label)
                    .selected_text(&machine_panel.selected_recipe_name)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut next_recipe, None, &machine_panel.no_recipe_label);
                        for recipe in &machine_panel.recipes {
                            ui.selectable_value(&mut next_recipe, Some(recipe.id), &recipe.name);
                        }
                    });
            }
            ui.separator();
            ui.label(RichText::new(&machine_panel.input_label).strong());
            if machine_panel.input_buffer.is_empty() {
                ui.small(&machine_panel.empty_label);
            } else {
                for entry in &machine_panel.input_buffer {
                    draw_machine_buffer_entry(ui, entry);
                }
            }
            ui.separator();
            ui.label(RichText::new(&machine_panel.output_label).strong());
            if machine_panel.output_buffer.is_empty() {
                ui.small(&machine_panel.empty_label);
            } else {
                for entry in &machine_panel.output_buffer {
                    draw_machine_buffer_entry(ui, entry);
                }
            }
            ui.separator();
            ui.small(format!(
                "{}: {}",
                machine_panel.insert_selected_label, machine_panel.selected_item_name
            ));
            if ui
                .add_enabled(
                    machine_panel.can_insert_selected,
                    egui::Button::new(&machine_panel.insert_selected_label),
                )
                .clicked()
            {
                let _ = session.insert_selected_into_machine_panel();
            }
            if ui
                .add_enabled(
                    machine_panel.can_extract_output,
                    egui::Button::new(&machine_panel.extract_output_label),
                )
                .clicked()
            {
                let _ = session.extract_from_machine_panel();
            }
        });
    if next_recipe != machine_panel.selected_recipe_id {
        let _ = session.set_machine_panel_recipe(next_recipe);
    }
    if !open {
        session.close_machine_panel();
    }
}

fn draw_machine_buffer_entry(ui: &mut egui::Ui, entry: &MachineBufferEntryViewModel) {
    let label = entry.durability_percent.map_or_else(
        || format!("{} x{}", entry.name, entry.count),
        |durability_percent| format!("{} x{} ({}%)", entry.name, entry.count, durability_percent),
    );
    ui.small(label);
}
