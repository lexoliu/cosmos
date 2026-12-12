pub mod achievements;
pub mod bottom_cluster;
pub mod build_tools;
pub mod chat;
pub mod compass;
pub mod crosshair;
pub mod debug;
pub mod hint;
pub mod machine;
pub mod pause_menu;
pub mod quickbar;
pub mod remote_overlay;
pub mod roster;
pub mod script_editor;
pub mod survival;
pub mod target;
pub mod toasts;
pub mod warning;

use std::time::Duration;

use crate::app::{AppScreen, CosmosApp};
use crate::camera::CameraState;
use crate::i18n::Localizer;
use crate::identity::FriendList;
use crate::interaction::{
    AchievementMenuViewModel, DebugOverlayViewModel, MachinePanelViewModel, SurvivalHudViewModel,
};
use crate::loading::LoadingPhase;
use crate::settings::CrosshairStyle;

pub use pause_menu::PauseMenuAction;
pub use toasts::VisibleToast;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HudOverlayState {
    pub minimal_hud: bool,
    pub show_build_tools: bool,
    pub show_players: bool,
    pub show_achievements: bool,
}

impl HudOverlayState {
    pub fn toggle_minimal_hud(&mut self) {
        self.minimal_hud = !self.minimal_hud;
    }

    pub fn toggle_build_tools(&mut self) {
        self.show_build_tools = !self.show_build_tools;
    }

    pub fn toggle_players(&mut self) {
        self.show_players = !self.show_players;
    }

    pub fn toggle_achievements(&mut self) {
        self.show_achievements = !self.show_achievements;
    }
}

pub struct InGameHudContext<'a> {
    pub camera: Option<CameraState>,
    pub debug_overlay_visible: bool,
    pub hud_overlay: &'a mut HudOverlayState,
    pub smoothed_fps: f32,
    pub visible_toasts: &'a [VisibleToast],
    pub chat_message_ages: &'a [Duration],
    pub frame_index: u32,
    pub can_host_current_session: bool,
    pub pause_menu_visible: bool,
    pub in_game_remote_loading_phase: Option<LoadingPhase>,
    pub localizer: &'a Localizer,
    pub friends: &'a FriendList,
    pub local_identity_code: cosmos_core::identity::IdentityCode,
    pub crosshair_style: CrosshairStyle,
    pub gameplay_settings: crate::settings::GameplaySettings,
}

pub struct InGameHudOutcome {
    pub pause_action: PauseMenuAction,
}

pub fn show_in_game(
    ctx: &egui::Context,
    app: &mut CosmosApp,
    hud_ctx: InGameHudContext<'_>,
) -> InGameHudOutcome {
    let AppScreen::InGame(session) = &mut app.screen else {
        panic!("show_in_game called outside InGame screen");
    };

    let localizer = hud_ctx.localizer;
    let hud_strings = &localizer.strings().hud;
    let hud = SurvivalHudViewModel::from_session(
        session,
        hud_ctx.camera,
        hud_ctx
            .visible_toasts
            .iter()
            .map(|toast| toast.toast.clone())
            .collect(),
        localizer,
        hud_ctx.gameplay_settings,
        hud_ctx.local_identity_code,
        hud_ctx.friends,
    );
    let debug_overlay = hud_ctx.debug_overlay_visible.then(|| {
        DebugOverlayViewModel::from_session(
            session,
            hud_ctx.smoothed_fps.round() as u16,
            hud_strings,
        )
    });
    let machine_panel = MachinePanelViewModel::from_session(session, hud_strings);
    let achievement_menu = hud_ctx.hud_overlay.show_achievements.then(|| {
        AchievementMenuViewModel::from_progress(session.achievements(), session.progress())
    });
    assert_eq!(
        hud_ctx.chat_message_ages.len(),
        session.chat().history().len(),
        "chat history tracker out of sync"
    );
    let screen_rect = ctx.content_rect();
    let chat_open = session.chat().is_open();
    let chat_left_offset = if screen_rect.width() < 1180.0 {
        176.0
    } else {
        196.0
    };
    let chat_panel_width = if chat_open {
        (screen_rect.width() * 0.3).clamp(280.0, 352.0)
    } else {
        (screen_rect.width() * 0.26).clamp(240.0, 320.0)
    };
    let chat_history_height = (screen_rect.height() * 0.18).clamp(120.0, 156.0);
    let quickbar_cluster_width = bottom_cluster::quickbar_cluster_width(hud.quickbar.len());
    let chat_right_edge = screen_rect.left() + chat_left_offset + chat_panel_width;
    let quickbar_left_edge = screen_rect.center().x - (quickbar_cluster_width / 2.0);
    let quickbar_bottom_offset = if chat_open && chat_right_edge > quickbar_left_edge - 24.0 {
        -128.0
    } else {
        -20.0
    };
    let compass_max_width = (screen_rect.width() * 0.6).clamp(280.0, 620.0);

    let minimal = hud_ctx.hud_overlay.minimal_hud;

    if !minimal {
        warning::draw_warning_overlay(ctx, &hud.warning_overlay, hud_ctx.frame_index);
        survival::draw_survival_cluster(ctx, &hud, hud_ctx.frame_index);
    }

    crosshair::draw_crosshair(ctx, hud_ctx.crosshair_style);

    if !minimal {
        target::draw_target_diagnostics(ctx, &hud);
        compass::draw_compass_strip(ctx, &hud, compass_max_width);
        hint::draw_hint(ctx, &hud);
        bottom_cluster::draw_bottom_cluster(ctx, session, &hud, quickbar_bottom_offset);
    }

    if hud_ctx.hud_overlay.show_build_tools {
        build_tools::draw_build_tools(ctx, session, &hud, localizer);
    }

    if !minimal {
        chat::draw_chat_area(
            ctx,
            session,
            &hud,
            chat::ChatAreaParams {
                chat_message_ages: hud_ctx.chat_message_ages,
                chat_left_offset,
                chat_panel_width,
                chat_history_height,
            },
        );
    }

    if hud_ctx.hud_overlay.show_players {
        roster::draw_player_roster(ctx, session, &hud, hud_strings);
    }

    if let Some(menu) = achievement_menu {
        achievements::draw_achievements(
            ctx,
            &hud.achievement_title,
            &menu,
            hud_ctx.hud_overlay.show_players,
        );
    }

    if !minimal {
        toasts::draw_toasts(ctx, hud_ctx.visible_toasts);
    }

    if !minimal && let Some(debug_overlay) = &debug_overlay {
        debug::draw_debug_overlay(ctx, debug_overlay);
    }

    if let Some(machine_panel) = machine_panel {
        machine::draw_machine_panel(ctx, session, &machine_panel);
    }

    script_editor::draw_script_editor(ctx, session, localizer);

    if let Some(phase) = hud_ctx.in_game_remote_loading_phase {
        remote_overlay::draw_remote_loading_overlay(ctx, phase, localizer);
    }

    let pause_action = if hud_ctx.pause_menu_visible {
        pause_menu::draw_pause_menu(
            ctx,
            localizer,
            hud_ctx.hud_overlay,
            hud_ctx.can_host_current_session,
        )
    } else {
        PauseMenuAction::None
    };

    if hud_ctx.frame_index.is_multiple_of(600) {
        ctx.request_repaint();
    }

    InGameHudOutcome { pause_action }
}

#[cfg(test)]
mod tests {
    use super::HudOverlayState;

    #[test]
    fn hud_overlay_defaults_to_minimal_surface_area() {
        let overlay = HudOverlayState::default();
        assert!(!overlay.minimal_hud);
        assert!(!overlay.show_build_tools);
        assert!(!overlay.show_players);
        assert!(!overlay.show_achievements);
    }

    #[test]
    fn hud_overlay_toggles_independent_panels() {
        let mut overlay = HudOverlayState::default();
        overlay.toggle_minimal_hud();
        overlay.toggle_build_tools();
        overlay.toggle_players();
        overlay.toggle_achievements();
        assert!(overlay.minimal_hud);
        assert!(overlay.show_build_tools);
        assert!(overlay.show_players);
        assert!(overlay.show_achievements);
    }
}

/// The bottom-left and bottom-centre clusters are laid out by egui, not by
/// arithmetic anyone can check by reading the source: each sizes itself to
/// its content and then anchors to the same screen edge. They overlapped in
/// the shipped build -- the quickbar capped its width at 640 while everything
/// else positioned against 468, so it ran underneath the survival meters.
///
/// egui runs headlessly, so the rectangles it actually produced can be
/// measured rather than assumed.
#[cfg(test)]
mod layout_tests {
    use crate::camera::CameraState;
    use crate::game_mode::GameMode;
    use crate::i18n::{Language, Localizer};
    use crate::identity::FriendList;
    use crate::ingame::InGameSession;
    use crate::interaction::SurvivalHudViewModel;
    use crate::settings::GameplaySettings;
    use cosmos_compiled_assets as compiled_assets;
    use cosmos_core::identity::IdentityCode;
    use cosmos_planet::{GameWorld, SpawnArea};
    /// Window sizes to lay the HUD out at. The narrow end is where two
    /// bottom-anchored clusters are most likely to meet in the middle.
    const WINDOW_SIZES: [(f32, f32); 4] = [
        (1024.0, 640.0),
        (1280.0, 720.0),
        (1600.0, 900.0),
        (1920.0, 1080.0),
    ];

    fn session_for_hud() -> InGameSession {
        let planets = compiled_assets::planets();
        let active_planet = planets
            .get_by_name("start")
            .expect("missing start planet")
            .clone();
        let mut world = GameWorld::new(
            planets,
            compiled_assets::biomes(),
            compiled_assets::vegetation(),
            compiled_assets::pois(),
            compiled_assets::creatures(),
            compiled_assets::behaviors(),
        );
        world.prewarm_spawn_area(&active_planet, SpawnArea::new(1, 1));
        InGameSession::new(
            world,
            active_planet,
            GameMode::Survival,
            compiled_assets::items(),
            compiled_assets::materials(),
            compiled_assets::machines(),
            compiled_assets::recipes(),
            compiled_assets::achievements(),
        )
    }

    fn hud_view_model(session: &mut InGameSession) -> SurvivalHudViewModel {
        let camera = CameraState::from_spawn(session.player_position());
        SurvivalHudViewModel::from_session(
            session,
            Some(camera),
            Vec::new(),
            &Localizer::load(Language::English),
            GameplaySettings {
                hints_enabled: true,
                coordinates_visible: true,
                ..GameplaySettings::default()
            },
            IdentityCode::from_bytes([9; 8]),
            &FriendList::default(),
        )
    }

    /// One window size, and the two bottom-anchored rectangles egui produced
    /// for it.
    struct MeasuredLayout {
        size: (f32, f32),
        survival: egui::Rect,
        quickbar: egui::Rect,
    }

    /// Lay both bottom clusters out at every window size and report the
    /// rectangles egui gave them.
    ///
    /// Two passes per size: the first sizes the auto-sized areas, the second
    /// positions them against those sizes, which is when the anchored
    /// rectangles become final. One session serves every size -- generating a
    /// spawn area costs far more than laying the HUD out does.
    fn bottom_cluster_rects() -> (usize, Vec<MeasuredLayout>) {
        let mut session = session_for_hud();
        let hud = hud_view_model(&mut session);
        let mut measured = Vec::with_capacity(WINDOW_SIZES.len());
        for size in WINDOW_SIZES {
            let ctx = egui::Context::default();
            let input = || egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(size.0, size.1),
                )),
                ..Default::default()
            };
            for _ in 0..2 {
                let _ = ctx.run(input(), |ctx| {
                    super::survival::draw_survival_cluster(ctx, &hud, 0);
                    super::bottom_cluster::draw_bottom_cluster(ctx, &mut session, &hud, -20.0);
                });
            }
            let area = |id: &str| {
                ctx.memory(|memory| memory.area_rect(egui::Id::new(id)))
                    .unwrap_or_else(|| panic!("{id} was never laid out"))
            };
            measured.push(MeasuredLayout {
                size,
                survival: area("survival_cluster"),
                quickbar: area("hud_bottom_cluster"),
            });
        }
        (hud.quickbar.len(), measured)
    }

    #[test]
    fn the_survival_cluster_never_overlaps_the_quickbar() {
        let (_, measured) = bottom_cluster_rects();
        for layout in measured {
            let MeasuredLayout {
                size,
                survival,
                quickbar,
            } = layout;
            assert!(
                !survival.intersects(quickbar),
                "at {size:?} the survival cluster {survival:?} overlaps the quickbar {quickbar:?}"
            );
        }
    }

    /// The rest of the HUD -- the chat panel's overlap check, the compass --
    /// positions against `quickbar_cluster_width`. That figure is only worth
    /// anything if egui lays the row out to match it, which is exactly what a
    /// hardcoded constant failed to do.
    #[test]
    fn the_quickbar_measures_the_width_the_rest_of_the_hud_assumes() {
        let (slot_count, measured) = bottom_cluster_rects();
        let expected = super::bottom_cluster::quickbar_cluster_width(slot_count);
        for layout in measured {
            assert!(
                (layout.quickbar.width() - expected).abs() <= 1.0,
                "at {:?} the quickbar measured {} wide but the chat and compass \
                 position against {expected}",
                layout.size,
                layout.quickbar.width()
            );
        }
    }
}
