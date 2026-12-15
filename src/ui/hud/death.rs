use std::time::Duration;

use egui::{Align2, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};

use crate::i18n::Localizer;
use crate::ingame::{DeathCause, DeathState};
use crate::ui::frames::chrome_panel_frame;
use crate::ui::visuals::translucent;

/// Duration (s) of the initial camera collapse + vignette fade before full death screen.
const DEATH_FADE_DURATION_S: f32 = 1.15;
/// Delay (s) before the centered death card begins fading in.
const DEATH_CARD_DELAY_S: f32 = 0.45;
/// Delay (s) before keyboard shortcut (`Enter` / `Space`) activates respawn.
const DEATH_HOTKEY_DELAY_S: f32 = 0.90;

/// Draws the animated death collapse overlay, death cause card, respawn button, and post-respawn
/// wake-up fade. Returns `true` when the player triggers respawn.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn draw_death_overlay(
    ctx: &egui::Context,
    death_state: Option<DeathState>,
    respawn_fade_progress: f32,
    localizer: &Localizer,
) -> bool {
    let screen_rect = ctx.content_rect();
    if screen_rect.width() <= 1.0 || screen_rect.height() <= 1.0 {
        return false;
    }

    if let Some(death) = death_state {
        let t = (death.elapsed_seconds / DEATH_FADE_DURATION_S).clamp(0.0, 1.0);
        let smooth_t = t * t * 2.0f32.mul_add(-t, 3.0);

        let (tint_rgb, accent) = death_palette(death.cause);
        let backdrop_alpha = (smooth_t * 178.0).round().clamp(0.0, 210.0) as u8;
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("death_backdrop"),
        ));
        painter.rect_filled(
            screen_rect,
            0.0,
            translucent(tint_rgb.0, tint_rgb.1, tint_rgb.2, backdrop_alpha),
        );

        let mut respawn_clicked = false;
        let card_t = ((death.elapsed_seconds - DEATH_CARD_DELAY_S) / 0.55).clamp(0.0, 1.0);
        if card_t > 0.0 {
            let card_smooth = card_t * card_t * 2.0f32.mul_add(-card_t, 3.0);
            let y_slide = (1.0 - card_smooth) * 18.0;
            let card_alpha = (card_smooth * 255.0).round().clamp(0.0, 255.0) as u8;
            respawn_clicked = draw_death_card(ctx, death, accent, card_alpha, y_slide, localizer);
        }

        if death.elapsed_seconds >= DEATH_HOTKEY_DELAY_S
            && ctx.input(|input| {
                input.key_pressed(egui::Key::Enter) || input.key_pressed(egui::Key::Space)
            })
        {
            respawn_clicked = true;
        }

        ctx.request_repaint_after(Duration::from_millis(16));
        return respawn_clicked;
    }

    if respawn_fade_progress > 0.001 {
        let fade = respawn_fade_progress * respawn_fade_progress;
        let alpha = (fade * 215.0).round().clamp(0.0, 220.0) as u8;
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("respawn_wakeup_fade"),
        ));
        painter.rect_filled(screen_rect, 0.0, translucent(8, 12, 18, alpha));
        ctx.request_repaint_after(Duration::from_millis(16));
    }

    false
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn draw_death_card(
    ctx: &egui::Context,
    death: DeathState,
    accent: Color32,
    card_alpha: u8,
    y_slide: f32,
    localizer: &Localizer,
) -> bool {
    let mut respawn_clicked = false;
    egui::Area::new("death_screen_card".into())
        .order(egui::Order::Tooltip)
        .anchor(Align2::CENTER_CENTER, [0.0, y_slide])
        .show(ctx, |ui| {
            let frame = egui::Frame {
                fill: translucent(10, 13, 20, ((f32::from(card_alpha) / 255.0) * 224.0) as u8),
                stroke: Stroke::new(
                    1.2_f32,
                    translucent(
                        accent.r(),
                        accent.g(),
                        accent.b(),
                        ((f32::from(card_alpha) / 255.0) * 145.0) as u8,
                    ),
                ),
                corner_radius: CornerRadius::same(12),
                inner_margin: Margin::symmetric(34, 26),
                shadow: chrome_panel_frame().shadow,
                ..Default::default()
            };
            frame.show(ui, |ui| {
                ui.set_min_width(300.0);
                ui.vertical_centered(|ui| {
                    ui.spacing_mut().item_spacing.y = 10.0;
                    ui.label(
                        RichText::new(localizer.get("hud.death_title"))
                            .size(28.0)
                            .strong()
                            .color(translucent(accent.r(), accent.g(), accent.b(), card_alpha)),
                    );
                    ui.label(
                        RichText::new(localizer.get(death_cause_key(death.cause)))
                            .size(15.0)
                            .color(translucent(232, 238, 246, card_alpha)),
                    );
                    let count_text = localizer
                        .get("hud.death_count")
                        .replace("{count}", &death.death_count.to_string());
                    ui.label(
                        RichText::new(count_text)
                            .small()
                            .color(translucent(164, 178, 196, card_alpha)),
                    );
                    ui.add_space(8.0);
                    let button = egui::Button::new(
                        RichText::new(localizer.get("hud.death_respawn"))
                            .size(15.0)
                            .strong()
                            .color(translucent(244, 248, 255, card_alpha)),
                    )
                    .min_size(Vec2::new(176.0, 38.0))
                    .fill(translucent(
                        accent.r().saturating_sub(35),
                        accent.g().saturating_sub(35),
                        accent.b().saturating_sub(35),
                        ((f32::from(card_alpha) / 255.0) * 185.0) as u8,
                    ))
                    .stroke(Stroke::new(
                        1.0_f32,
                        translucent(accent.r(), accent.g(), accent.b(), card_alpha),
                    ))
                    .corner_radius(CornerRadius::same(8));
                    if ui.add(button).clicked() {
                        respawn_clicked = true;
                    }
                });
            });
        });
    respawn_clicked
}

const fn death_palette(cause: DeathCause) -> ((u8, u8, u8), Color32) {
    match cause {
        DeathCause::Hypothermia => ((10, 24, 42), Color32::from_rgb(136, 214, 255)),
        DeathCause::Hyperthermia => ((38, 14, 8), Color32::from_rgb(255, 166, 84)),
        DeathCause::Suffocation => ((8, 12, 22), Color32::from_rgb(154, 198, 240)),
        DeathCause::Radiation => ((12, 28, 14), Color32::from_rgb(152, 240, 126)),
        DeathCause::Starvation | DeathCause::Injury => {
            ((36, 8, 12), Color32::from_rgb(245, 96, 102))
        }
    }
}

const fn death_cause_key(cause: DeathCause) -> &'static str {
    match cause {
        DeathCause::Hypothermia => "hud.death_cause_hypothermia",
        DeathCause::Hyperthermia => "hud.death_cause_hyperthermia",
        DeathCause::Suffocation => "hud.death_cause_suffocation",
        DeathCause::Starvation => "hud.death_cause_starvation",
        DeathCause::Radiation => "hud.death_cause_radiation",
        DeathCause::Injury => "hud.death_cause_injury",
    }
}
