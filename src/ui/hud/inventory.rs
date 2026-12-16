use cosmos_core::item::{HOTBAR_SIZE, ItemId, ItemKind, ItemStack};
use cosmos_core::recipe::HAND_CRAFT_MACHINE_MATERIAL;
use egui::{Align2, Color32, FontId, Pos2, Rect, RichText, Vec2};

use crate::game_mode::GameMode;
use crate::i18n::Localizer;
use crate::ingame::InGameSession;
use crate::ui::frames::compact_panel_frame;
use crate::ui::hud::crafting::{CraftingAction, CraftingPanelState, draw_crafting_panel};
use crate::ui::hud::quickbar::{self, SlotTileVisual};

const COLUMNS: usize = HOTBAR_SIZE;
const COLUMNS_F32: f32 = 9.0;
const SLOT_GAP: f32 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum CatalogCategory {
    #[default]
    All,
    Blocks,
    Tools,
    Components,
    Consumables,
}

impl CatalogCategory {
    const ALL: [Self; 5] = [
        Self::All,
        Self::Blocks,
        Self::Tools,
        Self::Components,
        Self::Consumables,
    ];

    const fn label_key(self) -> &'static str {
        match self {
            Self::All => "hud.category_all",
            Self::Blocks => "hud.category_blocks",
            Self::Tools => "hud.category_tools",
            Self::Components => "hud.category_components",
            Self::Consumables => "hud.category_consumables",
        }
    }

    const fn matches(self, kind: &ItemKind) -> bool {
        match self {
            Self::All => true,
            Self::Blocks => matches!(kind, ItemKind::Block { .. }),
            Self::Tools => matches!(kind, ItemKind::Tool { .. } | ItemKind::Equipment { .. }),
            Self::Components => matches!(kind, ItemKind::Component),
            Self::Consumables => {
                matches!(kind, ItemKind::Consumable { .. } | ItemKind::Fuel { .. })
            }
        }
    }
}

/// Draws the centered Inventory modal (`E` key): Survival 3×9 backpack + 1×9 hotbar,
/// plus a searchable/categorized full item catalog in Creative mode.
///
/// Returns `true` if the player clicked the close button.
pub fn draw_inventory_modal(
    ctx: &egui::Context,
    session: &mut InGameSession,
    localizer: &Localizer,
) -> bool {
    let mut close_requested = false;
    let is_creative = session.game_mode() == GameMode::Creative;
    let shift_held = ctx.input(|input| input.modifiers.shift);

    egui::Area::new("hud_inventory_modal".into())
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            compact_panel_frame()
                .inner_margin(egui::Margin::same(14))
                .show(ui, |ui| {
                    let grid_width =
                        COLUMNS_F32.mul_add(quickbar::SLOT_WIDTH, (COLUMNS_F32 - 1.0) * SLOT_GAP);
                    if is_creative {
                        ui.set_min_width(grid_width);
                        ui.set_max_width(grid_width + 16.0);
                    } else {
                        ui.set_min_width(grid_width + 332.0);
                        ui.set_max_width(grid_width + 380.0);
                    }

                    if draw_inventory_header(ui, session, localizer, is_creative) {
                        close_requested = true;
                    }
                    ui.add_space(6.0);

                    if is_creative {
                        draw_creative_catalog(ui, session, localizer, shift_held);
                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(6.0);
                        draw_backpack_and_hotbar(ui, session, localizer, shift_held);
                    } else {
                        ui.horizontal_top(|ui| {
                            ui.allocate_ui_with_layout(
                                Vec2::new(grid_width, 320.0),
                                egui::Layout::top_down(egui::Align::Min),
                                |ui| {
                                    draw_backpack_and_hotbar(ui, session, localizer, shift_held);
                                },
                            );
                            ui.add_space(10.0);
                            egui::Frame::new()
                                .fill(Color32::from_rgba_unmultiplied(12, 18, 28, 130))
                                .stroke(egui::Stroke::new(
                                    1.0_f32,
                                    Color32::from_rgba_unmultiplied(150, 190, 224, 48),
                                ))
                                .corner_radius(egui::CornerRadius::same(6))
                                .inner_margin(egui::Margin::same(8))
                                .show(ui, |ui| {
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(324.0, 320.0),
                                        egui::Layout::top_down(egui::Align::Min),
                                        |ui| {
                                            draw_hand_crafting_pane(ui, session, localizer);
                                        },
                                    );
                                });
                        });
                    }

                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(localizer.get("hud.inventory_hint"))
                            .font(FontId::proportional(10.5))
                            .color(Color32::from_rgb(146, 168, 190)),
                    );
                });
        });

    if let Some(held) = session.inventory().cursor() {
        draw_cursor_stack(ctx, session, localizer, held);
    }

    close_requested
}

fn draw_inventory_header(
    ui: &mut egui::Ui,
    session: &mut InGameSession,
    localizer: &Localizer,
    is_creative: bool,
) -> bool {
    let mut close_requested = false;
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(localizer.get("hud.inventory"))
                .font(FontId::proportional(16.0))
                .strong()
                .color(Color32::from_rgb(236, 244, 252)),
        );
        ui.label(
            RichText::new(localizer.get(session.game_mode().label_key()))
                .font(FontId::proportional(11.5))
                .color(Color32::from_rgb(132, 198, 244)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("×").clicked() {
                close_requested = true;
            }
            if is_creative
                && session.inventory().cursor().is_some()
                && ui
                    .button(localizer.get("hud.inventory_clear_cursor"))
                    .clicked()
            {
                session.inventory_creative_clear_cursor();
            }
        });
    });
    close_requested
}

fn draw_backpack_and_hotbar(
    ui: &mut egui::Ui,
    session: &mut InGameSession,
    localizer: &Localizer,
    shift_held: bool,
) {
    ui.label(
        RichText::new(localizer.get("hud.backpack"))
            .font(FontId::proportional(11.5))
            .color(Color32::from_rgb(174, 194, 214)),
    );
    ui.add_space(4.0);
    let total_slots = session.inventory().slots().len();
    let backpack_slots = total_slots.saturating_sub(HOTBAR_SIZE);
    let rows = backpack_slots.div_ceil(COLUMNS);
    ui.spacing_mut().item_spacing = Vec2::splat(SLOT_GAP);
    for row in 0..rows {
        ui.horizontal(|ui| {
            for col in 0..COLUMNS {
                let slot_index = HOTBAR_SIZE + row * COLUMNS + col;
                if slot_index >= total_slots {
                    break;
                }
                draw_interactive_slot(ui, session, localizer, slot_index, false, None, shift_held);
            }
        });
    }

    ui.add_space(8.0);
    ui.label(
        RichText::new(localizer.get("hud.hotbar"))
            .font(FontId::proportional(11.5))
            .color(Color32::from_rgb(174, 194, 214)),
    );
    ui.add_space(4.0);
    let selected_quickbar = session.selected_slot();
    ui.horizontal(|ui| {
        for hotbar_idx in 0..HOTBAR_SIZE {
            let slot_index = session.quickbar()[hotbar_idx];
            draw_interactive_slot(
                ui,
                session,
                localizer,
                slot_index,
                hotbar_idx == selected_quickbar,
                Some(hotbar_idx + 1),
                shift_held,
            );
        }
    });
}

fn draw_hand_crafting_pane(ui: &mut egui::Ui, session: &mut InGameSession, localizer: &Localizer) {
    ui.label(
        RichText::new(
            localizer
                .get_optional("hud.hand_crafting")
                .unwrap_or("Hand Crafting"),
        )
        .font(FontId::proportional(12.5))
        .strong()
        .color(Color32::from_rgb(214, 232, 248)),
    );
    ui.add_space(4.0);
    let state_id = egui::Id::new("inventory_hand_crafting_state");
    let mut state = ui.ctx().data_mut(|data| {
        data.get_temp::<CraftingPanelState>(state_id)
            .unwrap_or_default()
    });
    let entries = super::build_crafting_entries(session, HAND_CRAFT_MACHINE_MATERIAL, localizer);
    if let Some(CraftingAction::Craft(recipe_id)) = draw_crafting_panel(ui, &entries, &mut state) {
        let _ = session.craft_recipe(recipe_id);
    }
    ui.ctx().data_mut(|data| data.insert_temp(state_id, state));
}

fn draw_creative_catalog(
    ui: &mut egui::Ui,
    session: &mut InGameSession,
    localizer: &Localizer,
    shift_held: bool,
) {
    let search_id = egui::Id::new("creative_catalog_search");
    let cat_id = egui::Id::new("creative_catalog_category");

    let mut search = ui
        .ctx()
        .data_mut(|data| data.get_temp::<String>(search_id).unwrap_or_default());
    let mut category = ui
        .ctx()
        .data_mut(|data| data.get_temp::<CatalogCategory>(cat_id).unwrap_or_default());

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(localizer.get("hud.creative_catalog"))
                .font(FontId::proportional(11.5))
                .color(Color32::from_rgb(174, 194, 214)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add(
                egui::TextEdit::singleline(&mut search)
                    .desired_width(150.0)
                    .hint_text(localizer.get("hud.search_items")),
            );
        });
    });

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        for cat in CatalogCategory::ALL {
            if ui
                .selectable_label(category == cat, localizer.get(cat.label_key()))
                .clicked()
            {
                category = cat;
            }
        }
    });

    ui.ctx().data_mut(|data| {
        data.insert_temp(search_id, search.clone());
        data.insert_temp(cat_id, category);
    });

    ui.add_space(4.0);
    let query = search.trim().to_ascii_lowercase();
    let matching: Vec<(ItemId, String, String, u16, Option<u8>)> = session
        .items()
        .iter()
        .filter(|(_, def)| category.matches(&def.kind))
        .filter_map(|(id, def)| {
            let raw_name = def.name.as_ref();
            let label = localizer
                .get_optional(&format!("item.{raw_name}"))
                .unwrap_or(raw_name)
                .to_owned();
            if !query.is_empty()
                && !raw_name.to_ascii_lowercase().contains(&query)
                && !label.to_ascii_lowercase().contains(&query)
            {
                return None;
            }
            let dur = def.default_durability().map(|_| 100);
            Some((id, raw_name.to_owned(), label, def.max_stack, dur))
        })
        .collect();

    egui::ScrollArea::vertical()
        .id_salt("creative_catalog_scroll")
        .max_height(quickbar::SLOT_WIDTH.mul_add(3.0, SLOT_GAP.mul_add(2.0, 6.0)))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing = Vec2::splat(SLOT_GAP);
            for chunk in matching.chunks(COLUMNS) {
                ui.horizontal(|ui| {
                    for (item_id, raw_name, label, max_stack, dur) in chunk {
                        let response = quickbar::draw_slot_tile(
                            ui,
                            &SlotTileVisual {
                                item_id: raw_name,
                                label,
                                count: *max_stack,
                                durability_percent: *dur,
                                selected: false,
                                hotkey_badge: None,
                            },
                        );
                        if response.clicked() {
                            session.inventory_creative_take(*item_id, shift_held);
                        }
                    }
                });
            }
        });
}

fn draw_interactive_slot(
    ui: &mut egui::Ui,
    session: &mut InGameSession,
    localizer: &Localizer,
    slot_index: usize,
    selected: bool,
    hotkey_badge: Option<usize>,
    shift_held: bool,
) {
    let stack = session
        .inventory()
        .slots()
        .get(slot_index)
        .and_then(|slot| slot.stack);
    let (item_id, label, count, durability_percent) = describe_stack(session, localizer, stack);
    let response = quickbar::draw_slot_tile(
        ui,
        &SlotTileVisual {
            item_id: &item_id,
            label: &label,
            count,
            durability_percent,
            selected,
            hotkey_badge,
        },
    );
    if response.clicked() {
        if shift_held {
            session.inventory_quick_move_slot(slot_index);
        } else {
            session.inventory_click_slot(slot_index);
        }
    } else if response.secondary_clicked() {
        session.inventory_right_click_slot(slot_index);
    }
}

fn draw_cursor_stack(
    ctx: &egui::Context,
    session: &InGameSession,
    localizer: &Localizer,
    stack: ItemStack,
) {
    let Some(cursor_pos) = ctx.pointer_hover_pos() else {
        return;
    };
    let (item_id, label, count, durability_percent) =
        describe_stack(session, localizer, Some(stack));
    let rect = Rect::from_center_size(
        Pos2::new(cursor_pos.x + 14.0, cursor_pos.y + 14.0),
        Vec2::splat(quickbar::SLOT_WIDTH),
    );
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Tooltip,
        egui::Id::new("inventory_cursor_stack"),
    ));
    quickbar::draw_slot_contents(
        &painter,
        rect,
        &SlotTileVisual {
            item_id: &item_id,
            label: &label,
            count,
            durability_percent,
            selected: false,
            hotkey_badge: None,
        },
    );
}

fn describe_stack(
    session: &InGameSession,
    localizer: &Localizer,
    stack: Option<ItemStack>,
) -> (String, String, u16, Option<u8>) {
    let Some(stack) = stack else {
        return ("empty".to_owned(), String::new(), 0, None);
    };
    let raw_id = session
        .items()
        .name_of(stack.item)
        .unwrap_or("empty")
        .to_owned();
    let label = localizer
        .get_optional(&format!("item.{raw_id}"))
        .unwrap_or(&raw_id)
        .to_owned();
    let durability_percent = stack.durability.map(|durability| {
        let max_durability = session.items()[stack.item]
            .default_durability()
            .unwrap_or(1)
            .max(1);
        u8::try_from((durability.min(max_durability) * 100) / max_durability)
            .expect("durability percentage fits in u8")
    });
    (raw_id, label, stack.count, durability_percent)
}
