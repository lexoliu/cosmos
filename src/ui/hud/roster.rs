use egui::{Align2, Color32, RichText};

use crate::interaction::SurvivalHudViewModel;
use crate::ui::hud::chat::{ChatUiAction, draw_player_chat_action_label};
use crate::ui::visuals::{accent_color, game_panel_frame};

pub fn draw_player_roster(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    hud: &SurvivalHudViewModel,
    hud_strings: &crate::i18n::HudStrings,
) {
    if hud.player_roster.players.is_empty() {
        return;
    }
    egui::Window::new("player_roster_panel")
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .default_width(260.0)
        .anchor(Align2::RIGHT_TOP, [-16.0, 96.0])
        .frame(game_panel_frame())
        .show(ctx, |ui| {
            ui.label(
                RichText::new(&hud.player_roster.title)
                    .heading()
                    .color(accent_color()),
            );
            ui.separator();
            egui::ScrollArea::vertical()
                .max_height(220.0)
                .show(ui, |ui| {
                    let mut chat_action = None;
                    for player in &hud.player_roster.players {
                        let muted = session.chat().is_muted(&player.display_name);
                        ui.horizontal_wrapped(|ui| {
                            let color = if player.is_self {
                                Color32::from_rgb(120, 220, 160)
                            } else if muted {
                                Color32::from_rgb(150, 150, 150)
                            } else {
                                Color32::WHITE
                            };
                            draw_player_chat_action_label(
                                ui,
                                &player.display_name,
                                &player.display_name,
                                color,
                                muted,
                                !player.is_self,
                                hud,
                                &mut chat_action,
                            );
                            if player.is_self {
                                ui.small(
                                    RichText::new(&hud_strings.player_badge_you)
                                        .color(Color32::from_rgb(120, 220, 160)),
                                );
                            }
                            if player.is_friend {
                                ui.small(
                                    RichText::new(&hud_strings.player_badge_friend)
                                        .color(Color32::from_rgb(120, 180, 255)),
                                );
                            }
                        });
                    }
                    if let Some(action) = chat_action {
                        match action {
                            ChatUiAction::Whisper(player) => {
                                session.chat_mut().begin_whisper(&player);
                            }
                            ChatUiAction::ToggleMute(player) => {
                                let _ = session.chat_mut().toggle_mute_with_feedback(&player);
                            }
                        }
                    }
                });
        });
}
