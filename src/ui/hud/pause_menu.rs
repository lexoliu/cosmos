use crate::ui::visuals::translucent;
use egui::{Align2, Color32, RichText, Vec2};

use crate::i18n::Localizer;
use crate::ui::hud::HudOverlayState;
use crate::ui::visuals::{accent_color, game_panel_frame};

/// Action the caller should take after the pause menu returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseMenuAction {
    None,
    Resume,
    HostGame,
    ReturnToMenu,
    ExitGame,
}

pub fn draw_pause_menu(
    ctx: &egui::Context,
    localizer: &Localizer,
    hud_overlay: &mut HudOverlayState,
    can_host: bool,
) -> PauseMenuAction {
    let strings = &localizer.strings().pause_menu;
    let screen_rect = ctx.content_rect();

    let scrim_painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Middle,
        egui::Id::new("pause_menu_scrim"),
    ));
    scrim_painter.rect_filled(
        screen_rect,
        0.0,
        translucent(0, 0, 0, 140),
    );

    let mut action = PauseMenuAction::None;

    egui::Area::new("pause_menu".into())
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            game_panel_frame().show(ui, |ui| {
                ui.set_min_width(320.0);
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                ui.vertical_centered_justified(|ui| {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(&strings.title)
                            .heading()
                            .color(accent_color()),
                    );
                    ui.add_space(6.0);

                    if ui.button(&strings.resume).clicked() {
                        action = PauseMenuAction::Resume;
                    }

                    ui.separator();

                    let achievements_button = egui::Button::new(&strings.achievements)
                        .selected(hud_overlay.show_achievements);
                    if ui.add(achievements_button).clicked() {
                        hud_overlay.toggle_achievements();
                    }

                    let players_button =
                        egui::Button::new(&strings.players).selected(hud_overlay.show_players);
                    if ui.add(players_button).clicked() {
                        hud_overlay.toggle_players();
                    }

                    let build_tools_button = egui::Button::new(&strings.build_tools)
                        .selected(hud_overlay.show_build_tools);
                    if ui.add(build_tools_button).clicked() {
                        hud_overlay.toggle_build_tools();
                    }

                    if can_host {
                        ui.separator();
                        if ui.button(&strings.host_game).clicked() {
                            action = PauseMenuAction::HostGame;
                        }
                    }

                    ui.separator();

                    if ui.button(&strings.return_to_menu).clicked() {
                        action = PauseMenuAction::ReturnToMenu;
                    }
                    if ui.button(&strings.exit_game).clicked() {
                        action = PauseMenuAction::ExitGame;
                    }
                });
            });
        });

    action
}
