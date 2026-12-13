use egui::{Align2, RichText, Vec2};

use crate::i18n::Localizer;
use crate::ui::hud::HudOverlayState;
use crate::ui::visuals::{accent_color, game_panel_frame, translucent};

/// Action the caller should take after the pause menu returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseMenuAction {
    /// No action triggered this frame.
    None,
    /// Resume gameplay.
    Resume,
    /// Open Settings without discarding the live session.
    OpenSettings,
    /// Capture a high-quality reference screenshot.
    ReferenceScreenshot,
    /// Open the running singleplayer world as a hosted multiplayer server.
    HostGame,
    /// Save and return to the start menu.
    ReturnToMenu,
    /// Save and exit the application.
    ExitGame,
}

/// Renders the centered in-game pause menu overlay.
pub fn draw_pause_menu(
    ctx: &egui::Context,
    localizer: &Localizer,
    hud_overlay: &mut HudOverlayState,
    can_host: bool,
) -> PauseMenuAction {
    let screen_rect = ctx.content_rect();

    let scrim_painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Middle,
        egui::Id::new("pause_menu_scrim"),
    ));
    scrim_painter.rect_filled(screen_rect, 0.0, translucent(0, 0, 0, 140));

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
                        RichText::new(localizer.get("pause_menu.title"))
                            .heading()
                            .color(accent_color()),
                    );
                    ui.add_space(6.0);

                    if ui.button(localizer.get("pause_menu.resume")).clicked() {
                        action = PauseMenuAction::Resume;
                    }
                    if ui.button(localizer.get("pause_menu.settings")).clicked() {
                        action = PauseMenuAction::OpenSettings;
                    }
                    if ui
                        .button(localizer.get("pause_menu.reference_screenshot"))
                        .clicked()
                    {
                        action = PauseMenuAction::ReferenceScreenshot;
                    }

                    ui.separator();

                    let achievements_button =
                        egui::Button::new(localizer.get("pause_menu.achievements"))
                            .selected(hud_overlay.show_achievements);
                    if ui.add(achievements_button).clicked() {
                        hud_overlay.toggle_achievements();
                    }

                    let players_button = egui::Button::new(localizer.get("pause_menu.players"))
                        .selected(hud_overlay.show_players);
                    if ui.add(players_button).clicked() {
                        hud_overlay.toggle_players();
                    }

                    let build_tools_button =
                        egui::Button::new(localizer.get("pause_menu.build_tools"))
                            .selected(hud_overlay.show_build_tools);
                    if ui.add(build_tools_button).clicked() {
                        hud_overlay.toggle_build_tools();
                    }

                    if can_host {
                        ui.separator();
                        if ui.button(localizer.get("pause_menu.host_game")).clicked() {
                            action = PauseMenuAction::HostGame;
                        }
                    }

                    ui.separator();

                    if ui
                        .button(localizer.get("pause_menu.return_to_menu"))
                        .clicked()
                    {
                        action = PauseMenuAction::ReturnToMenu;
                    }
                    if ui.button(localizer.get("pause_menu.exit_game")).clicked() {
                        action = PauseMenuAction::ExitGame;
                    }
                });
            });
        });

    action
}
