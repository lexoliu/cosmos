pub mod fade;
pub mod fonts;
pub mod frames;
pub mod hud;
pub mod loading;
pub mod settings;
pub mod start_menu;
pub mod visuals;

use std::time::Duration;

use egui::TextureHandle;

use crate::app::{AppScreen, CosmosApp};
use crate::camera::CameraState;

pub use hud::{HudOverlayState, InGameHudContext, PauseMenuAction, VisibleToast, show_in_game};

pub struct ScreenUiOutcome {
    pub pause_action: PauseMenuAction,
}

#[expect(clippy::too_many_arguments)]
pub fn draw_screen_ui(
    ctx: &egui::Context,
    app: &mut CosmosApp,
    camera: Option<CameraState>,
    debug_overlay_visible: bool,
    hud_overlay: &mut HudOverlayState,
    pause_menu_visible: bool,
    smoothed_fps: f32,
    visible_toasts: &[VisibleToast],
    chat_message_ages: &[Duration],
    frame_index: u32,
    save_thumbnail: Option<&TextureHandle>,
) -> ScreenUiOutcome {
    let localizer = app.localizer.clone();
    let local_identity_code = app.local_identity.code();
    let local_pubkey = app.local_identity.public_key().to_bytes();
    let friends = app.friends.clone();
    let can_host_current_session = app.can_host_current_session();
    let in_game_remote_loading_phase = app.in_game_remote_loading_phase();
    let crosshair_style = app.settings.gameplay.crosshair_style;
    let gameplay_settings = app.settings.gameplay;
    ctx.set_zoom_factor(app.settings.accessibility.ui_scale);

    if matches!(app.screen, AppScreen::StartMenu(_)) {
        start_menu::draw_start_menu(ctx, app, &localizer, save_thumbnail);
        return ScreenUiOutcome {
            pause_action: PauseMenuAction::None,
        };
    }
    if matches!(app.screen, AppScreen::Settings(_)) {
        settings::draw_settings(ctx, app, &localizer);
        return ScreenUiOutcome {
            pause_action: PauseMenuAction::None,
        };
    }

    let mut pause_action = PauseMenuAction::None;
    match &mut app.screen {
        AppScreen::Loading(session) => {
            loading::draw_loading(ctx, session.state(), &localizer);
        }
        AppScreen::RemoteLoading(state) => {
            loading::draw_loading(ctx, state.state(), &localizer);
        }
        AppScreen::InGame(_) => {
            let outcome = show_in_game(
                ctx,
                app,
                InGameHudContext {
                    camera,
                    debug_overlay_visible,
                    hud_overlay,
                    smoothed_fps,
                    visible_toasts,
                    chat_message_ages,
                    frame_index,
                    can_host_current_session,
                    pause_menu_visible,
                    in_game_remote_loading_phase,
                    localizer: &localizer,
                    friends: &friends,
                    local_identity_code,
                    local_pubkey,
                    controls: app.settings.controls,
                    gamepad: app.settings.gamepad,
                    crosshair_style,
                    gameplay_settings,
                },
            );
            pause_action = outcome.pause_action;
        }
        AppScreen::StartMenu(_) => unreachable!("start menu handled before UI match"),
        AppScreen::Settings(_) => unreachable!("settings screen handled before UI match"),
        AppScreen::Exiting => {}
    }

    ScreenUiOutcome { pause_action }
}
