//! Data-driven Crafting & Workbench HUD component matching the glassmorphic
//! inventory/machine dark UI style.

use egui::{Align2, Color32, CornerRadius, FontId, Margin, RichText, Sense, Stroke, Vec2};

use crate::ui::frames::{compact_panel_frame, hud_chip_frame};
use crate::ui::visuals::{accent_color, translucent};

/// Category filter tabs displayed at the top of the crafting panel.
#[allow(dead_code)]
pub const CRAFTING_CATEGORIES: [&str; 5] = ["All", "Tools", "Base", "Industry", "Space"];

/// Read-only view-model describing a single craftable recipe row.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub struct CraftingEntryView {
    /// Stable recipe identifier.
    pub recipe_id: u16,
    /// Localized recipe display name.
    pub display_name: String,
    /// Progression category (`"Tools"`, `"Base"`, `"Industry"`, `"Space"`).
    pub category: String,
    /// Required ingredient tuples `(item_name, have, need)`.
    pub inputs: Vec<(String, u32, u32)>,
    /// Output item display name.
    pub output_name: String,
    /// Output item stack count produced per craft.
    pub output_count: u16,
    /// Whether the player currently has all ingredients (and required station) to craft.
    pub craftable: bool,
    /// Crafting station badge label (e.g. `"Hand"`, `"Workbench"`, `"Assembler"`).
    pub station_label: String,
}

/// Persistent UI selection and filter state for the crafting panel.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub struct CraftingPanelState {
    /// Active index into [`CRAFTING_CATEGORIES`] (`0` = All).
    pub selected_category: usize,
    /// Case-insensitive substring filter applied to recipe/output/ingredient names.
    pub search_query: String,
    /// Currently highlighted recipe ID, if any.
    pub selected_recipe: Option<u16>,
}

/// User action emitted when clicking a craft button.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum CraftingAction {
    /// Request crafting one batch of `recipe_id`.
    Craft(u16),
}

/// Filters `entries` by the selected category, search query, and optional craftable-only flag.
#[must_use]
#[allow(dead_code)]
pub fn filter_crafting_entries<'a>(
    entries: &'a [CraftingEntryView],
    state: &CraftingPanelState,
    craftable_only: bool,
) -> Vec<&'a CraftingEntryView> {
    let category_idx = if state.selected_category < CRAFTING_CATEGORIES.len() {
        state.selected_category
    } else {
        0
    };
    let query = state.search_query.trim().to_ascii_lowercase();

    entries
        .iter()
        .filter(|entry| category_matches(category_idx, &entry.category))
        .filter(|entry| !craftable_only || entry.craftable)
        .filter(|entry| {
            if query.is_empty() {
                return true;
            }
            entry.display_name.to_ascii_lowercase().contains(&query)
                || entry.output_name.to_ascii_lowercase().contains(&query)
                || entry.station_label.to_ascii_lowercase().contains(&query)
                || entry
                    .inputs
                    .iter()
                    .any(|(name, _, _)| name.to_ascii_lowercase().contains(&query))
        })
        .collect()
}

fn category_matches(category_idx: usize, entry_category: &str) -> bool {
    let cat = entry_category.trim();
    match category_idx {
        1 => {
            cat.eq_ignore_ascii_case("tools")
                || cat.eq_ignore_ascii_case("tool")
                || cat.eq_ignore_ascii_case("equipment")
        }
        2 => {
            cat.eq_ignore_ascii_case("base")
                || cat.eq_ignore_ascii_case("blocks")
                || cat.eq_ignore_ascii_case("survival")
                || cat.eq_ignore_ascii_case("shelter")
        }
        3 => {
            cat.eq_ignore_ascii_case("industry")
                || cat.eq_ignore_ascii_case("machines")
                || cat.eq_ignore_ascii_case("components")
                || cat.eq_ignore_ascii_case("power")
        }
        4 => {
            cat.eq_ignore_ascii_case("space")
                || cat.eq_ignore_ascii_case("ship")
                || cat.eq_ignore_ascii_case("aerospace")
        }
        _ => true,
    }
}

/// Renders the standalone centered Workbench modal (`compact_panel_frame` style).
#[allow(dead_code)]
pub fn draw_crafting_modal(
    ctx: &egui::Context,
    title: &str,
    entries: &[CraftingEntryView],
    state: &mut CraftingPanelState,
    open: &mut bool,
) -> Option<CraftingAction> {
    if !*open {
        return None;
    }

    let mut action = None;
    let mut close_requested = false;

    egui::Area::new("hud_crafting_modal".into())
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            compact_panel_frame()
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.set_min_width(380.0);
                    ui.set_max_width(440.0);

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(title)
                                .font(FontId::proportional(16.0))
                                .strong()
                                .color(Color32::from_rgb(236, 244, 252)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("×").clicked() {
                                close_requested = true;
                            }
                        });
                    });

                    ui.add_space(6.0);
                    action = draw_crafting_panel(ui, entries, state);
                });
        });

    if close_requested {
        *open = false;
    }
    action
}

/// Renders the embeddable crafting panel (suitable inside Inventory's right-hand pane
/// or inside [`draw_crafting_modal`]).
#[allow(dead_code)]
pub fn draw_crafting_panel(
    ui: &mut egui::Ui,
    entries: &[CraftingEntryView],
    state: &mut CraftingPanelState,
) -> Option<CraftingAction> {
    let craftable_filter_id = ui.id().with("crafting_craftable_only");
    let mut craftable_only = ui
        .ctx()
        .data_mut(|data| data.get_temp::<bool>(craftable_filter_id).unwrap_or(false));

    // Top search + craftable filter bar.
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.search_query)
                .desired_width(170.0)
                .hint_text("Search recipes..."),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let craftable_count = entries.iter().filter(|e| e.craftable).count();
            let filter_label = format!("Ready ({craftable_count})");
            let text_color = if craftable_only {
                Color32::from_rgb(144, 242, 180)
            } else {
                Color32::from_rgb(198, 214, 230)
            };
            if ui
                .selectable_label(
                    craftable_only,
                    RichText::new(filter_label).size(11.5).color(text_color),
                )
                .clicked()
            {
                craftable_only = !craftable_only;
            }
        });
    });

    ui.ctx()
        .data_mut(|data| data.insert_temp(craftable_filter_id, craftable_only));

    ui.add_space(5.0);

    // Category tabs: All / Tools / Base / Industry / Space.
    if state.selected_category >= CRAFTING_CATEGORIES.len() {
        state.selected_category = 0;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
        for (idx, label) in CRAFTING_CATEGORIES.iter().enumerate() {
            let selected = state.selected_category == idx;
            let tab_text = RichText::new(*label).size(11.5).color(if selected {
                Color32::from_rgb(236, 246, 255)
            } else {
                Color32::from_rgb(184, 202, 222)
            });
            if ui.selectable_label(selected, tab_text).clicked() {
                state.selected_category = idx;
            }
        }
    });

    ui.add_space(6.0);
    let filtered = filter_crafting_entries(entries, state, craftable_only);
    let mut action = None;

    let list_height = ui.available_height().clamp(180.0, 340.0);
    egui::ScrollArea::vertical()
        .id_salt(ui.id().with("crafting_recipe_scroll"))
        .max_height(list_height)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            if filtered.is_empty() {
                ui.add_space(16.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("No matching recipes")
                            .font(FontId::proportional(12.5))
                            .color(Color32::from_rgb(154, 174, 196)),
                    );
                });
                return;
            }

            ui.spacing_mut().item_spacing.y = 6.0;
            for entry in filtered {
                if let Some(clicked_action) = draw_recipe_card(ui, entry, state) {
                    action = Some(clicked_action);
                }
            }
        });

    action
}

fn draw_recipe_card(
    ui: &mut egui::Ui,
    entry: &CraftingEntryView,
    state: &mut CraftingPanelState,
) -> Option<CraftingAction> {
    let is_selected = state.selected_recipe == Some(entry.recipe_id);
    let (fill, border) = if is_selected {
        (translucent(28, 46, 68, 210), accent_color())
    } else if entry.craftable {
        (translucent(20, 38, 34, 190), translucent(92, 210, 146, 110))
    } else {
        (translucent(16, 21, 30, 175), translucent(180, 214, 240, 32))
    };

    let mut action = None;
    let card = egui::Frame {
        fill,
        stroke: Stroke::new(if is_selected { 1.4_f32 } else { 1.0_f32 }, border),
        corner_radius: CornerRadius::same(6),
        inner_margin: Margin::symmetric(10, 7),
        ..Default::default()
    };

    let response = card
        .show(ui, |ui| {
            ui.set_min_width((ui.available_width() - 4.0).max(120.0));
            ui.horizontal(|ui| {
                // Craftable indicator dot.
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                let dot_color = if entry.craftable {
                    Color32::from_rgb(104, 228, 152)
                } else {
                    Color32::from_rgb(112, 128, 148)
                };
                ui.painter()
                    .circle_filled(dot_rect.center(), 3.2, dot_color);

                let title = if entry.output_count > 1 {
                    format!("{} ×{}", entry.display_name, entry.output_count)
                } else {
                    entry.display_name.clone()
                };
                ui.label(
                    RichText::new(title)
                        .font(FontId::proportional(13.0))
                        .strong()
                        .color(if entry.craftable {
                            Color32::from_rgb(236, 246, 255)
                        } else {
                            Color32::from_rgb(176, 190, 206)
                        }),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let craft_btn = ui.add_enabled(
                        entry.craftable,
                        egui::Button::new(
                            RichText::new("Craft")
                                .font(FontId::proportional(11.5))
                                .strong(),
                        )
                        .min_size(Vec2::new(54.0, 22.0)),
                    );
                    if craft_btn.clicked() {
                        state.selected_recipe = Some(entry.recipe_id);
                        action = Some(CraftingAction::Craft(entry.recipe_id));
                    }

                    if !entry.station_label.is_empty() {
                        hud_chip_frame(false).show(ui, |ui| {
                            ui.label(
                                RichText::new(&entry.station_label)
                                    .font(FontId::proportional(10.0))
                                    .color(Color32::from_rgb(176, 204, 232)),
                            );
                        });
                    }
                });
            });

            if !entry.inputs.is_empty() {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
                    for (item_name, have, need) in &entry.inputs {
                        draw_ingredient_badge(ui, item_name, *have, *need);
                    }
                });
            }
        })
        .response;

    if response.interact(Sense::click()).clicked() {
        state.selected_recipe = Some(entry.recipe_id);
    }

    action
}

fn draw_ingredient_badge(ui: &mut egui::Ui, item_name: &str, have: u32, need: u32) {
    let sufficient = have >= need;
    let (fill, stroke, text_color) = if sufficient {
        (
            translucent(30, 98, 60, 145),
            translucent(102, 222, 148, 125),
            Color32::from_rgb(154, 244, 184),
        )
    } else {
        (
            translucent(108, 38, 42, 130),
            translucent(220, 104, 108, 115),
            Color32::from_rgb(240, 150, 150),
        )
    };

    egui::Frame {
        fill,
        stroke: Stroke::new(1.0_f32, stroke),
        corner_radius: CornerRadius::same(4),
        inner_margin: Margin::symmetric(6, 2),
        ..Default::default()
    }
    .show(ui, |ui| {
        ui.label(
            RichText::new(format!("{item_name} {have}/{need}"))
                .font(FontId::monospace(10.5))
                .color(text_color),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::{
        CraftingAction, CraftingEntryView, CraftingPanelState, draw_crafting_modal,
        draw_crafting_panel, filter_crafting_entries,
    };

    fn sample_entries() -> Vec<CraftingEntryView> {
        vec![
            CraftingEntryView {
                recipe_id: 1,
                display_name: "Stone Pickaxe".to_owned(),
                category: "Tools".to_owned(),
                inputs: vec![("Wood".to_owned(), 4, 2), ("Stone".to_owned(), 5, 3)],
                output_name: "Stone Pickaxe".to_owned(),
                output_count: 1,
                craftable: true,
                station_label: "Hand".to_owned(),
            },
            CraftingEntryView {
                recipe_id: 2,
                display_name: "Solar Panel".to_owned(),
                category: "Industry".to_owned(),
                inputs: vec![("Copper".to_owned(), 1, 2), ("Glass".to_owned(), 4, 4)],
                output_name: "Solar Panel".to_owned(),
                output_count: 1,
                craftable: false,
                station_label: "Workbench".to_owned(),
            },
            CraftingEntryView {
                recipe_id: 3,
                display_name: "Thruster Block".to_owned(),
                category: "Space".to_owned(),
                inputs: vec![
                    ("Steel".to_owned(), 6, 6),
                    ("Silicon Chip".to_owned(), 2, 1),
                ],
                output_name: "Thruster Block".to_owned(),
                output_count: 1,
                craftable: true,
                station_label: "Assembler".to_owned(),
            },
        ]
    }

    #[test]
    fn filters_by_category_search_and_craftable_flag() {
        let entries = sample_entries();
        let mut state = CraftingPanelState {
            selected_category: 1,
            search_query: String::new(),
            selected_recipe: None,
        };
        let tools = filter_crafting_entries(&entries, &state, false);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].recipe_id, 1);

        state.selected_category = 0;
        let ready = filter_crafting_entries(&entries, &state, true);
        assert_eq!(ready.len(), 2);

        state.search_query = "copper".to_owned();
        let copper_match = filter_crafting_entries(&entries, &state, false);
        assert_eq!(copper_match.len(), 1);
        assert_eq!(copper_match[0].recipe_id, 2);
    }

    #[test]
    fn renders_embedded_panel_and_modal_without_panicking() {
        let entries = sample_entries();
        let mut state = CraftingPanelState::default();
        let mut open = true;
        let ctx = egui::Context::default();
        let mut action: Option<CraftingAction> = None;

        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                action = draw_crafting_panel(ui, &entries, &mut state);
            });
            let _ = draw_crafting_modal(ctx, "Workbench", &entries, &mut state, &mut open);
        });
        assert!(action.is_none());
        assert!(open);
    }
}
