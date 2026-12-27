pub mod achievements;
pub mod bottom_cluster;
pub mod build_tools;
pub mod chat;
pub mod compass;
pub mod crafting;
pub mod crosshair;
pub mod death;
pub mod debug;
pub mod hint;
pub mod inventory;
pub mod machine;
pub mod pause_menu;
pub mod pilot;
pub mod power_overlay;
pub mod quickbar;
pub mod remote_overlay;
pub mod roster;
pub mod script_editor;
pub mod survival;
pub mod target;
pub mod toasts;
pub mod warning;
pub mod world_overlays;

use std::time::Duration;

use cosmos_core::recipe::HAND_CRAFT_MACHINE_MATERIAL;
use cosmos_core::voxel::MaterialId;
use cosmos_physics::InputFocus;

use crate::app::{AppScreen, CosmosApp};
use crate::camera::CameraState;
use crate::i18n::Localizer;
use crate::identity::FriendList;
use crate::ingame::InGameSession;
use crate::interaction::{
    AchievementMenuViewModel, DebugOverlayViewModel, MachinePanelViewModel, SurvivalHudViewModel,
};
use crate::loading::LoadingPhase;
use crate::settings::CrosshairStyle;

#[allow(unused_imports)]
pub use crafting::{
    CRAFTING_CATEGORIES, CraftingAction, CraftingEntryView, CraftingPanelState,
    draw_crafting_modal, draw_crafting_panel, filter_crafting_entries,
};
pub use pause_menu::PauseMenuAction;
#[allow(unused_imports)]
pub use pilot::{PILOT_CONTROL_LEGEND, PilotNavContext, draw_pilot_hud};
#[allow(unused_imports)]
pub use power_overlay::{
    PowerBadgeStatus, PowerBadgeSummary, classify_power_badge, draw_power_badge,
};
pub use toasts::VisibleToast;

/// Visibility toggles for non-essential HUD sub-panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[expect(clippy::struct_excessive_bools)]
pub struct HudOverlayState {
    /// The last button press came from a gamepad.
    pub gamepad_prompts: bool,
    /// Hide non-essential HUD chrome (F1).
    pub minimal_hud: bool,
    /// Show build tools & blueprint panel (F2).
    pub show_build_tools: bool,
    /// Show multiplayer roster panel (F5).
    pub show_players: bool,
    /// Show achievement progression tree (F4).
    pub show_achievements: bool,
    /// Show player inventory / Creative catalog modal (E).
    pub show_inventory: bool,
    /// Show compact top-right FPS counter badge (F6).
    pub show_fps_overlay: bool,
}

impl HudOverlayState {
    /// Toggles minimal HUD mode.
    pub const fn toggle_minimal_hud(&mut self) {
        self.minimal_hud = !self.minimal_hud;
    }

    /// Toggles build tools panel.
    pub const fn toggle_build_tools(&mut self) {
        self.show_build_tools = !self.show_build_tools;
    }

    /// Toggles multiplayer roster panel.
    pub const fn toggle_players(&mut self) {
        self.show_players = !self.show_players;
    }

    /// Toggles achievement tree panel.
    pub const fn toggle_achievements(&mut self) {
        self.show_achievements = !self.show_achievements;
    }

    /// Toggles player inventory / Creative catalog modal.
    pub const fn toggle_inventory(&mut self) {
        self.show_inventory = !self.show_inventory;
    }

    /// Toggles compact FPS counter badge.
    pub const fn toggle_fps_overlay(&mut self) {
        self.show_fps_overlay = !self.show_fps_overlay;
    }
}

/// Read-only per-frame inputs required to render the in-game HUD.
#[derive(Debug)]
pub struct InGameHudContext<'a> {
    /// Active camera state.
    pub camera: Option<CameraState>,
    /// Whether F3 debug overlay is visible.
    pub debug_overlay_visible: bool,
    /// Toggleable HUD panel flags.
    pub hud_overlay: &'a mut HudOverlayState,
    /// Smoothed frame rate.
    pub smoothed_fps: f32,
    /// Active achievement unlock toasts.
    pub visible_toasts: &'a [VisibleToast],
    /// Elapsed ages for each chat history line.
    pub chat_message_ages: &'a [Duration],
    /// Monotonic frame counter.
    pub frame_index: u32,
    /// Whether singleplayer -> host promotion is available.
    pub can_host_current_session: bool,
    /// Whether pause menu is open.
    pub pause_menu_visible: bool,
    /// Remote loading overlay phase, if active.
    pub in_game_remote_loading_phase: Option<LoadingPhase>,
    /// Active localizer.
    pub localizer: &'a Localizer,
    /// Local client friend list.
    pub friends: &'a FriendList,
    /// Local player identity code.
    pub local_identity_code: cosmos_core::identity::IdentityCode,
    /// Local player Ed25519 public key bytes.
    pub local_pubkey: [u8; 32],
    /// Bindings shown alongside contextual interaction prompts.
    pub controls: crate::settings::InputBindings,
    /// Bindings for the gamepad action chips.
    pub gamepad: crate::settings::GamepadBindings,
    /// Active crosshair style.
    pub crosshair_style: CrosshairStyle,
    /// Active gameplay settings.
    pub gameplay_settings: crate::settings::GameplaySettings,
}

/// Output produced by [`show_in_game`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InGameHudOutcome {
    /// Pause menu action clicked this frame.
    pub pause_action: PauseMenuAction,
}

struct HudLayout {
    chat_left_offset: f32,
    chat_bottom_offset: f32,
    chat_panel_width: f32,
    chat_history_height: f32,
    quickbar_bottom_offset: f32,
    compass_max_width: f32,
}

fn compute_hud_layout(ctx: &egui::Context, chat_open: bool, _quickbar_len: usize) -> HudLayout {
    let screen_rect = ctx.content_rect();
    // Anchor chat at bottom-left clear of the bottom-center hotbar row.
    let chat_left_offset = 16.0;
    let chat_bottom_offset = -96.0;
    let chat_panel_width = if chat_open {
        (screen_rect.width() * 0.3).clamp(260.0, 352.0)
    } else {
        (screen_rect.width() * 0.26).clamp(240.0, 320.0)
    };
    let chat_history_height = (screen_rect.height() * 0.18).clamp(120.0, 156.0);
    let quickbar_bottom_offset = -20.0;
    let compass_max_width = (screen_rect.width() * 0.6).clamp(280.0, 620.0);
    HudLayout {
        chat_left_offset,
        chat_bottom_offset,
        chat_panel_width,
        chat_history_height,
        quickbar_bottom_offset,
        compass_max_width,
    }
}

struct OptionalHudPanels {
    debug_overlay: Option<DebugOverlayViewModel>,
    machine_panel: Option<MachinePanelViewModel>,
    achievement_menu: Option<AchievementMenuViewModel>,
}

fn draw_hud_primary_layers(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    hud: &SurvivalHudViewModel,
    hud_ctx: &InGameHudContext<'_>,
    layout: &HudLayout,
) {
    let minimal = hud_ctx.hud_overlay.minimal_hud;
    let piloting = session.input_focus() == InputFocus::FlightControl;
    if !minimal {
        world_overlays::draw_world_overlays(
            ctx,
            hud_ctx.camera,
            hud_ctx.gameplay_settings.camera_fov_degrees,
            &hud.world_overlays,
        );
        warning::draw_warning_overlay(
            ctx,
            &hud.warning_overlay,
            hud_ctx.frame_index,
            hud.next_hint.is_some(),
        );
        if !hud_ctx.hud_overlay.show_inventory && !piloting {
            survival::draw_survival_cluster(
                ctx,
                hud,
                hud_ctx.frame_index,
                layout.quickbar_bottom_offset,
            );
        }
    }

    if !hud_ctx.pause_menu_visible
        && !hud_ctx.hud_overlay.show_inventory
        && session.crafting_station().is_none()
        && !session.chat().is_open()
        && session.machine_panel().is_none()
        && session.script_editor().is_none()
        && !session.is_dead()
        && !piloting
    {
        crosshair::draw_crosshair(
            ctx,
            hud_ctx.crosshair_style,
            session.mining_session().progress_fraction(),
        );
        if !minimal {
            target::draw_target(ctx, hud, hud_ctx);
        }
    }

    if !minimal {
        if piloting {
            if let Some(bundle) = session.pilot_hud_bundle() {
                let target_ref = bundle
                    .target_planet
                    .as_ref()
                    .map(|(name, dist_km)| (name.as_str(), *dist_km));
                let nav = PilotNavContext {
                    planet_name: Some(bundle.planet_name.as_str()),
                    target_planet: target_ref,
                    vertical_speed_m_s: Some(bundle.vertical_speed_m_s),
                    orbital_velocity_ratio: bundle.orbital_velocity_ratio,
                };
                pilot::draw_pilot_hud(ctx, &bundle.view_model, nav, InputFocus::FlightControl);
            }
        } else {
            compass::draw_compass_strip(ctx, hud, layout.compass_max_width);
            hint::draw_hint(ctx, hud);
            if !hud_ctx.hud_overlay.show_inventory {
                bottom_cluster::draw_bottom_cluster(
                    ctx,
                    session,
                    hud,
                    layout.quickbar_bottom_offset,
                );
            }
        }
    }
}

fn draw_hud_secondary_panels(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    hud: &SurvivalHudViewModel,
    hud_ctx: &InGameHudContext<'_>,
    layout: &HudLayout,
    panels: &OptionalHudPanels,
) {
    let localizer = hud_ctx.localizer;
    let minimal = hud_ctx.hud_overlay.minimal_hud;

    if hud_ctx.hud_overlay.show_build_tools {
        build_tools::draw_build_tools(ctx, session, hud, localizer, hud_ctx.local_pubkey);
    }
    if !minimal {
        chat::draw_chat_area(
            ctx,
            session,
            hud,
            chat::ChatAreaParams {
                chat_message_ages: hud_ctx.chat_message_ages,
                chat_left_offset: layout.chat_left_offset,
                chat_bottom_offset: layout.chat_bottom_offset,
                chat_panel_width: layout.chat_panel_width,
                chat_history_height: layout.chat_history_height,
            },
        );
    }
    if hud_ctx.hud_overlay.show_players {
        roster::draw_player_roster(ctx, session, hud, localizer);
    }
    if let Some(menu) = &panels.achievement_menu {
        achievements::draw_achievements(
            ctx,
            &hud.achievement_title,
            menu,
            hud_ctx.hud_overlay.show_players,
        );
    }
    if !minimal {
        toasts::draw_toasts(
            ctx,
            hud_ctx.visible_toasts,
            hud_ctx.hud_overlay.show_fps_overlay,
        );
    }
    if !minimal && let Some(debug_overlay) = &panels.debug_overlay {
        debug::draw_debug_overlay(ctx, debug_overlay);
    }
    if hud_ctx.hud_overlay.show_fps_overlay {
        debug::draw_fps_overlay(ctx, hud_ctx.smoothed_fps);
    }
    if let Some(machine_panel) = &panels.machine_panel {
        machine::draw_machine_panel(ctx, session, machine_panel);
    }
    script_editor::draw_script_editor(ctx, session, localizer);
    if let Some(phase) = hud_ctx.in_game_remote_loading_phase {
        remote_overlay::draw_remote_loading_overlay(ctx, phase, localizer);
    }
}

/// Renders all active in-game HUD overlays and panels.
#[expect(clippy::needless_pass_by_value)]
pub fn show_in_game(
    ctx: &egui::Context,
    app: &mut CosmosApp,
    hud_ctx: InGameHudContext<'_>,
) -> InGameHudOutcome {
    let AppScreen::InGame(session) = &mut app.screen else {
        panic!("show_in_game called outside InGame screen");
    };

    let localizer = hud_ctx.localizer;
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
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rounded_fps = hud_ctx.smoothed_fps.clamp(0.0, f32::from(u16::MAX)).round() as u16;
    let panels = OptionalHudPanels {
        debug_overlay: hud_ctx
            .debug_overlay_visible
            .then(|| DebugOverlayViewModel::from_session(session, rounded_fps, localizer)),
        machine_panel: MachinePanelViewModel::from_session(session, localizer),
        achievement_menu: hud_ctx.hud_overlay.show_achievements.then(|| {
            AchievementMenuViewModel::from_localized_progress(
                session.achievements(),
                session.progress(),
                localizer,
            )
        }),
    };
    assert_eq!(
        hud_ctx.chat_message_ages.len(),
        session.chat().history().len(),
        "chat history tracker out of sync"
    );
    let layout = compute_hud_layout(ctx, session.chat().is_open(), hud.quickbar.len());

    draw_hud_primary_layers(ctx, session, &hud, &hud_ctx, &layout);
    draw_hud_secondary_panels(ctx, session, &hud, &hud_ctx, &layout, &panels);

    if hud_ctx.hud_overlay.show_inventory
        && !hud_ctx.pause_menu_visible
        && !session.is_dead()
        && inventory::draw_inventory_modal(ctx, session, localizer)
    {
        hud_ctx.hud_overlay.show_inventory = false;
        session.inventory_close_cleanup();
    }
    if let Some(station) = session.crafting_station()
        && !hud_ctx.pause_menu_visible
        && !session.is_dead()
    {
        let station_name = session
            .materials()
            .name_of(station.station_material)
            .unwrap_or("workbench");
        let title = localizer
            .get_optional(&format!("machine.{station_name}"))
            .or_else(|| localizer.get_optional(&format!("material.{station_name}")))
            .unwrap_or(station_name)
            .to_owned();
        let state_id = egui::Id::new(("crafting_modal_state", station.station_material));
        let mut state = ctx.data_mut(|data| {
            data.get_temp::<CraftingPanelState>(state_id)
                .unwrap_or_default()
        });
        let entries = build_crafting_entries(session, station.station_material, localizer);
        let mut open = true;
        if let Some(CraftingAction::Craft(recipe_id)) =
            crafting::draw_crafting_modal(ctx, &title, &entries, &mut state, &mut open)
        {
            let _ = session.craft_recipe(recipe_id);
        }
        ctx.data_mut(|data| data.insert_temp(state_id, state));
        if !open {
            session.close_crafting_station();
        }
    }
    let pause_action = if hud_ctx.pause_menu_visible && !session.is_dead() {
        pause_menu::draw_pause_menu(
            ctx,
            localizer,
            hud_ctx.hud_overlay,
            hud_ctx.can_host_current_session,
        )
    } else {
        PauseMenuAction::None
    };

    if death::draw_death_overlay(
        ctx,
        session.death_state(),
        session.respawn_fade_progress(),
        localizer,
    ) {
        let _ = session.respawn_after_death();
    }

    if hud_ctx.frame_index.is_multiple_of(600) {
        ctx.request_repaint();
    }

    InGameHudOutcome { pause_action }
}

pub(super) fn build_crafting_entries(
    session: &InGameSession,
    station_material: MaterialId,
    localizer: &Localizer,
) -> Vec<CraftingEntryView> {
    session
        .crafting_recipe_snapshots(station_material)
        .into_iter()
        .map(|snap| {
            let display_name = localizer
                .get_optional(&format!("recipe.{}", snap.name))
                .or_else(|| localizer.get_optional(&format!("item.{}", snap.output_key)))
                .or_else(|| localizer.get_optional(&format!("material.{}", snap.output_key)))
                .unwrap_or(&snap.name)
                .to_owned();
            let output_name = localizer
                .get_optional(&format!("item.{}", snap.output_key))
                .or_else(|| localizer.get_optional(&format!("material.{}", snap.output_key)))
                .unwrap_or(&snap.output_key)
                .to_owned();
            let inputs = snap
                .inputs
                .into_iter()
                .map(|(key, have, need)| {
                    let label = localizer
                        .get_optional(&format!("item.{key}"))
                        .or_else(|| localizer.get_optional(&format!("material.{key}")))
                        .unwrap_or(&key)
                        .to_owned();
                    (label, have, need)
                })
                .collect();
            let station_label = if snap.station_material == HAND_CRAFT_MACHINE_MATERIAL {
                "Hand".to_owned()
            } else {
                let raw = session
                    .materials()
                    .name_of(snap.station_material)
                    .unwrap_or("station");
                let base = localizer
                    .get_optional(&format!("machine.{raw}"))
                    .or_else(|| localizer.get_optional(&format!("material.{raw}")))
                    .unwrap_or(raw);
                if snap.station_powered {
                    base.to_owned()
                } else {
                    format!("{base} (No Power)")
                }
            };
            CraftingEntryView {
                recipe_id: snap.recipe_id,
                display_name,
                category: snap.category.to_owned(),
                inputs,
                output_name,
                output_count: snap.output_count,
                craftable: snap.craftable,
                station_label,
            }
        })
        .collect()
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
        assert!(!overlay.show_fps_overlay);
    }

    #[test]
    fn hud_overlay_toggles_independent_panels() {
        let mut overlay = HudOverlayState::default();
        overlay.toggle_minimal_hud();
        overlay.toggle_build_tools();
        overlay.toggle_players();
        overlay.toggle_achievements();
        overlay.toggle_fps_overlay();
        assert!(overlay.minimal_hud);
        assert!(overlay.show_build_tools);
        assert!(overlay.show_players);
        assert!(overlay.show_achievements);
        assert!(overlay.show_fps_overlay);
    }
}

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

    struct MeasuredLayout {
        size: (f32, f32),
        survival: egui::Rect,
        quickbar: egui::Rect,
    }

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
                    super::survival::draw_survival_cluster(ctx, &hud, 0, -20.0);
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

    #[test]
    fn smart_contextual_survival_indicators_hide_when_nominal_and_surface_on_hazards() {
        let mut session = session_for_hud();
        let mut hud = hud_view_model(&mut session);

        let nominal = super::survival::ContextualStatusFlags::from_hud(&hud);
        assert!(!nominal.any_active());

        hud.oxygen_value = 60;
        let low_o2 = super::survival::ContextualStatusFlags::from_hud(&hud);
        assert!(low_o2.show_oxygen);
        assert!(low_o2.any_active());

        hud.oxygen_value = 100;
        hud.body_temperature_band = crate::interaction::SurvivalHazardBand::Warning;
        assert!(super::survival::ContextualStatusFlags::from_hud(&hud).show_temperature);

        hud.body_temperature_band = crate::interaction::SurvivalHazardBand::Safe;
        hud.radiation_value = 12;
        assert!(super::survival::ContextualStatusFlags::from_hud(&hud).show_radiation);

        hud.radiation_value = 0;
        hud.body_silhouette.left_leg.health_value = 70;
        assert!(super::survival::ContextualStatusFlags::from_hud(&hud).show_injuries);
    }

    #[test]
    fn creative_mode_hud_hides_survival_vitals_and_hints_while_keeping_hotbar() {
        let mut session = session_for_hud();
        session.set_game_mode(GameMode::Creative);
        let hud = hud_view_model(&mut session);

        assert!(!hud.show_survival_vitals());
        assert!(hud.next_hint.is_none());
        assert_eq!(super::survival::survival_strip_height(&hud), 0.0);
        assert!(!super::survival::ContextualStatusFlags::from_hud(&hud).any_active());

        let ctx = egui::Context::default();
        let input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            ..Default::default()
        };
        for _ in 0..2 {
            let _ = ctx.run(input(), |ctx| {
                super::survival::draw_survival_cluster(ctx, &hud, 0, -20.0);
                super::bottom_cluster::draw_bottom_cluster(ctx, &mut session, &hud, -20.0);
                super::debug::draw_fps_overlay(ctx, 61.9);
            });
        }
        assert!(
            ctx.memory(|m| m.area_rect(egui::Id::new("survival_cluster")))
                .is_none(),
            "Creative mode must not lay out the survival vitals strip"
        );
        assert!(
            ctx.memory(|m| m.area_rect(egui::Id::new("hud_bottom_cluster")))
                .is_some(),
            "Creative mode must keep the quickbar visible"
        );
        let fps_rect = ctx
            .memory(|m| m.area_rect(egui::Id::new("hud_fps_overlay")))
            .expect("FPS overlay badge must be laid out when enabled");
        assert!(
            fps_rect.right() > 1100.0 && fps_rect.top() < 60.0,
            "FPS badge should anchor in the top-right corner, got {fps_rect:?}"
        );
    }

    #[test]
    fn inventory_modal_lays_out_in_survival_and_creative_modes() {
        let localizer = Localizer::load(Language::English);
        for mode in [GameMode::Survival, GameMode::Creative] {
            let mut session = session_for_hud();
            session.set_game_mode(mode);
            let ctx = egui::Context::default();
            let input = || egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 720.0),
                )),
                ..Default::default()
            };
            for _ in 0..2 {
                let _ = ctx.run(input(), |ctx| {
                    let _ = super::inventory::draw_inventory_modal(ctx, &mut session, &localizer);
                });
            }
            let rect = ctx
                .memory(|m| m.area_rect(egui::Id::new("hud_inventory_modal")))
                .unwrap_or_else(|| panic!("inventory modal failed to lay out in {mode:?} mode"));
            assert!(
                rect.min.x >= 0.0
                    && rect.max.x <= 1280.0
                    && rect.min.y >= 0.0
                    && rect.max.y <= 720.0
                    && rect.width() <= 1100.0
                    && rect.height() <= 640.0,
                "inventory modal must fit cleanly inside 1280x720 viewport in {mode:?} mode, got {rect:?}"
            );
        }
    }
}
