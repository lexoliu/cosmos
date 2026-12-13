use std::time::Duration;

use egui::{Align2, Color32, RichText};

use crate::interaction::{ChatEntry, ChatMessageKind, SurvivalHudViewModel};
use crate::ui::fade::{chat_message_alpha, visible_chat_history_start};
use crate::ui::frames::{chrome_panel_frame, compact_panel_frame, with_alpha};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatUiAction {
    Whisper(String),
    ToggleMute(String),
}

pub const fn chat_color(kind: &ChatMessageKind) -> Color32 {
    match kind {
        ChatMessageKind::Player => Color32::WHITE,
        ChatMessageKind::Whisper { .. } => Color32::from_rgb(180, 140, 255),
        ChatMessageKind::System => Color32::from_rgb(140, 200, 255),
        ChatMessageKind::PlayerJoined => Color32::from_rgb(120, 220, 160),
        ChatMessageKind::PlayerLeft => Color32::from_rgb(220, 170, 120),
        ChatMessageKind::Death => Color32::from_rgb(255, 110, 110),
        ChatMessageKind::AchievementUnlock => Color32::from_rgb(255, 220, 90),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_player_chat_action_label(
    ui: &mut egui::Ui,
    label: &str,
    player_name: &str,
    color: Color32,
    muted: bool,
    allow_whisper: bool,
    hud: &SurvivalHudViewModel,
    chat_action: &mut Option<ChatUiAction>,
) {
    let response =
        ui.add(egui::Label::new(RichText::new(label).color(color)).sense(egui::Sense::click()));
    if allow_whisper && response.clicked() {
        *chat_action = Some(ChatUiAction::Whisper(player_name.to_owned()));
    }
    response.context_menu(|ui| {
        if allow_whisper && ui.button(&hud.chat_action_whisper).clicked() {
            *chat_action = Some(ChatUiAction::Whisper(player_name.to_owned()));
            ui.close();
        }
        let mute_label = if muted {
            &hud.chat_action_unmute
        } else {
            &hud.chat_action_mute
        };
        if ui.button(mute_label).clicked() {
            *chat_action = Some(ChatUiAction::ToggleMute(player_name.to_owned()));
            ui.close();
        }
    });
}

pub fn draw_chat_history_entries(
    ui: &mut egui::Ui,
    hud: &SurvivalHudViewModel,
    chat: &crate::interaction::ChatState,
    history: &[ChatEntry],
    chat_message_ages: &[Duration],
    visible_chat_start: usize,
    chat_open: bool,
) -> Option<ChatUiAction> {
    let mut chat_action = None;
    for (index, entry) in history.iter().enumerate().skip(visible_chat_start) {
        let alpha = chat_message_alpha(chat_message_ages[index], chat_open);
        if alpha == 0 {
            continue;
        }
        let color = with_alpha(chat_color(&entry.kind), alpha);
        let sender = entry.sender.clone();
        let player_entry = matches!(
            entry.kind,
            ChatMessageKind::Player | ChatMessageKind::Whisper { .. }
        );
        let sender_muted = player_entry && chat.is_muted(&sender);
        ui.horizontal_wrapped(|ui| {
            if player_entry {
                draw_player_chat_action_label(
                    ui,
                    &format!("{sender}:"),
                    &sender,
                    color,
                    sender_muted,
                    true,
                    hud,
                    &mut chat_action,
                );
            } else {
                ui.colored_label(color, format!("{}:", entry.sender));
            }
            ui.colored_label(color, &entry.content);
        });
    }
    chat_action
}

#[allow(clippy::struct_field_names)]
pub struct ChatAreaParams<'a> {
    pub chat_message_ages: &'a [Duration],
    pub chat_left_offset: f32,
    pub chat_panel_width: f32,
    pub chat_history_height: f32,
}

#[allow(clippy::needless_pass_by_value)]
pub fn draw_chat_area(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    hud: &SurvivalHudViewModel,
    params: ChatAreaParams<'_>,
) {
    let chat_open = session.chat().is_open();
    let visible_chat_start = visible_chat_history_start(params.chat_message_ages, chat_open);
    if !chat_open && visible_chat_start >= session.chat().history().len() {
        return;
    }
    egui::Area::new("chat_area".into())
        .anchor(
            Align2::LEFT_BOTTOM,
            [
                params.chat_left_offset,
                if chat_open { -20.0 } else { -16.0 },
            ],
        )
        .show(ctx, |ui| {
            let chat_frame = if chat_open {
                chrome_panel_frame()
            } else {
                compact_panel_frame()
            };
            chat_frame.show(ui, |ui| {
                ui.set_min_width(params.chat_panel_width);
                let history = session.chat().history();
                let chat_action = if chat_open {
                    egui::ScrollArea::vertical()
                        .id_salt("open_chat_history")
                        .auto_shrink([false, false])
                        .stick_to_bottom(true)
                        .max_height(params.chat_history_height)
                        .show(ui, |ui| {
                            draw_chat_history_entries(
                                ui,
                                hud,
                                session.chat(),
                                history,
                                params.chat_message_ages,
                                visible_chat_start,
                                chat_open,
                            )
                        })
                        .inner
                } else {
                    draw_chat_history_entries(
                        ui,
                        hud,
                        session.chat(),
                        history,
                        params.chat_message_ages,
                        visible_chat_start,
                        chat_open,
                    )
                };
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
                if chat_open {
                    ui.separator();
                    let response = ui.add(
                        egui::TextEdit::singleline(session.chat_mut().draft_mut())
                            .hint_text("")
                            .desired_width(params.chat_panel_width - 24.0),
                    );
                    response.request_focus();
                    if response.lost_focus() && ctx.input(|i| i.key_pressed(egui::Key::Enter)) {
                        let _ = session.submit_chat("player-local");
                    }
                }
            });
        });
}
