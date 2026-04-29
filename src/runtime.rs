use egui::{FontData, FontDefinitions, FontFamily, TextureHandle};
use egui_wgpu::{Renderer, RendererOptions, ScreenDescriptor};
use egui_winit::State as EguiState;
use gilrs::{Axis, Button, EventType, GamepadId, Gilrs};
use image::codecs::jpeg::JpegEncoder;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::app::{AppScreen, CosmosApp};
use crate::camera::{CameraMove, CameraState};
use crate::game_mode::GameMode;
use crate::i18n::Language;
use crate::interaction::AchievementToastViewModel;
use crate::loading::LoadingPhase;
use crate::network_session::{RemoteEvent, RemoteSessionController};
use crate::render_bridge::RenderBridge;
use crate::save;
use crate::settings::{
    BindingAction, CharacterBinding, GamepadBindingAction, GamepadButtonBinding, PendingBinding,
};
use crate::ui::fade::{TOAST_VISIBLE_DURATION, toast_alpha};
use crate::ui::fonts::load_japanese_font;
use crate::ui::{HudOverlayState, PauseMenuAction, VisibleToast, draw_screen_ui};
use cosmos_render::GpuContext;

struct ActiveToast {
    toast: AchievementToastViewModel,
    created_at: Instant,
}

struct EguiRuntime {
    ctx: egui::Context,
    state: EguiState,
    renderer: Renderer,
    toasts: Vec<ActiveToast>,
    chat_message_times: Vec<Instant>,
}

struct SaveThumbnailTexture {
    path: std::path::PathBuf,
    texture: TextureHandle,
}

fn fps_cap_interval(fps_cap: Option<u16>) -> Option<Duration> {
    fps_cap.map(|fps| Duration::from_secs_f64(1.0 / f64::from(fps)))
}

const DAY_LENGTH_TICKS: u64 = 24_000;
const PLANET_AXIAL_TILT_RADIANS: f32 = 0.39; // ~22.4 degrees, close to Earth.

/// Map a world tick to the unit sun direction. The sun rotates in the X-Y
/// plane with an offset for axial tilt so it doesn't pass exactly through the
/// zenith every noon. y > 0 means above the horizon (daytime); y < 0 means
/// below (night).
fn sun_direction_from_tick(world_tick: u64) -> [f32; 3] {
    let phase = (world_tick % DAY_LENGTH_TICKS) as f32 / DAY_LENGTH_TICKS as f32;
    let angle = phase * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2; // sunrise at phase 0.25
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let tilt_cos = PLANET_AXIAL_TILT_RADIANS.cos();
    let tilt_sin = PLANET_AXIAL_TILT_RADIANS.sin();
    // Rotate the basic (cos, sin, 0) sun position around the X axis by the
    // axial tilt so the sun arcs across the sky instead of across the equator.
    let x = cos_a;
    let y = sin_a * tilt_cos;
    let z = sin_a * tilt_sin;
    let length = (x * x + y * y + z * z).sqrt().max(1e-4);
    [x / length, y / length, z / length]
}

pub struct ClientRuntime {
    app: CosmosApp,
    gilrs: Gilrs,
    active_gamepad: Option<GamepadId>,
    runtime: tokio::runtime::Runtime,
    window: Option<std::sync::Arc<Window>>,
    window_id: Option<WindowId>,
    gpu: Option<GpuContext>,
    egui: Option<EguiRuntime>,
    render_bridge: RenderBridge,
    remote_session: Option<RemoteSessionController>,
    camera: Option<CameraState>,
    save_thumbnail: Option<SaveThumbnailTexture>,
    frame_index: u32,
    scene_uploaded: bool,
    next_redraw_at: Option<Instant>,
    debug_overlay_visible: bool,
    hud_overlay: HudOverlayState,
    pause_menu_visible: bool,
    last_frame_started_at: Option<Instant>,
    smoothed_fps: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputAction {
    None,
    MenuNext,
    MenuPrev,
    MenuModeNext,
    MenuModePrev,
    Activate,
    OpenChat,
    ToggleScriptEditor,
    TogglePauseMenu,
    Move(CameraMove),
    SelectQuickbar(usize),
    ReturnToMenu,
    Exit,
    BreakTarget,
    InteractTarget,
    QuickbarPrevious,
    QuickbarNext,
}

impl ClientRuntime {
    pub fn new(app: CosmosApp) -> Self {
        let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
        let gilrs = Gilrs::new().expect("failed to initialize gamepad input");
        Self {
            app,
            gilrs,
            active_gamepad: None,
            runtime,
            window: None,
            window_id: None,
            gpu: None,
            egui: None,
            render_bridge: RenderBridge::new(),
            remote_session: None,
            camera: None,
            save_thumbnail: None,
            frame_index: 0,
            scene_uploaded: false,
            next_redraw_at: None,
            debug_overlay_visible: false,
            hud_overlay: HudOverlayState::default(),
            pause_menu_visible: false,
            last_frame_started_at: None,
            smoothed_fps: 0.0,
        }
    }

    fn map_gamepad_button(button: Button) -> Option<GamepadButtonBinding> {
        match button {
            Button::South => Some(GamepadButtonBinding::South),
            Button::East => Some(GamepadButtonBinding::East),
            Button::North => Some(GamepadButtonBinding::North),
            Button::West => Some(GamepadButtonBinding::West),
            Button::LeftTrigger => Some(GamepadButtonBinding::LeftTrigger),
            Button::RightTrigger => Some(GamepadButtonBinding::RightTrigger),
            Button::LeftTrigger2 => Some(GamepadButtonBinding::LeftTrigger2),
            Button::RightTrigger2 => Some(GamepadButtonBinding::RightTrigger2),
            Button::Select => Some(GamepadButtonBinding::Select),
            Button::Start => Some(GamepadButtonBinding::Start),
            Button::DPadUp => Some(GamepadButtonBinding::DPadUp),
            Button::DPadDown => Some(GamepadButtonBinding::DPadDown),
            Button::DPadLeft => Some(GamepadButtonBinding::DPadLeft),
            Button::DPadRight => Some(GamepadButtonBinding::DPadRight),
            _ => None,
        }
    }

    fn poll_gamepad(&mut self, event_loop: &ActiveEventLoop) {
        while let Some(event) = self.gilrs.next_event() {
            self.active_gamepad = Some(event.id);
            match event.event {
                EventType::Connected => {
                    self.active_gamepad = Some(event.id);
                }
                EventType::Disconnected => {
                    if self.active_gamepad == Some(event.id) {
                        self.active_gamepad = self.gilrs.gamepads().next().map(|(id, _)| id);
                    }
                }
                EventType::ButtonPressed(button, _) => {
                    if let Some(binding) = Self::map_gamepad_button(button) {
                        self.handle_gamepad_button_pressed(event_loop, binding);
                    }
                }
                _ => {}
            }
        }
        self.apply_gamepad_axes();
    }

    fn handle_gamepad_button_pressed(
        &mut self,
        event_loop: &ActiveEventLoop,
        binding: GamepadButtonBinding,
    ) {
        let pending_binding = match &self.app.screen {
            AppScreen::Settings(state) => state.awaiting_binding,
            AppScreen::StartMenu(_)
            | AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Exiting => None,
        };
        if let Some(PendingBinding::Gamepad(action)) = pending_binding {
            self.app.rebind_gamepad_control(action, binding);
            if let AppScreen::Settings(state) = &mut self.app.screen {
                state.awaiting_binding = None;
            }
            self.update_window_title();
            return;
        }
        if pending_binding.is_some() {
            return;
        }
        let action = match &self.app.screen {
            AppScreen::StartMenu(_) => match binding {
                GamepadButtonBinding::DPadDown => InputAction::MenuNext,
                GamepadButtonBinding::DPadUp => InputAction::MenuPrev,
                GamepadButtonBinding::DPadRight => InputAction::MenuModeNext,
                GamepadButtonBinding::DPadLeft => InputAction::MenuModePrev,
                GamepadButtonBinding::South => InputAction::Activate,
                GamepadButtonBinding::East | GamepadButtonBinding::Start => InputAction::Exit,
                _ => InputAction::None,
            },
            AppScreen::Loading(_) | AppScreen::RemoteLoading(_) => InputAction::None,
            AppScreen::InGame(session) => {
                if session.chat().is_open() {
                    match binding {
                        GamepadButtonBinding::East => InputAction::Activate,
                        _ => InputAction::None,
                    }
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::OpenChat)
                    == binding
                {
                    InputAction::OpenChat
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::ToggleScriptEditor)
                    == binding
                {
                    InputAction::ToggleScriptEditor
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::InteractTarget)
                    == binding
                {
                    InputAction::InteractTarget
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::BreakTarget)
                    == binding
                {
                    InputAction::BreakTarget
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::QuickbarPrevious)
                    == binding
                {
                    InputAction::QuickbarPrevious
                } else if self
                    .app
                    .settings
                    .gamepad
                    .binding(GamepadBindingAction::QuickbarNext)
                    == binding
                {
                    InputAction::QuickbarNext
                } else if binding == GamepadButtonBinding::Start {
                    InputAction::ReturnToMenu
                } else {
                    InputAction::None
                }
            }
            AppScreen::Settings(_) => match binding {
                GamepadButtonBinding::East | GamepadButtonBinding::Start => {
                    InputAction::ReturnToMenu
                }
                _ => InputAction::None,
            },
            AppScreen::Exiting => InputAction::Exit,
        };
        self.apply_input_action(event_loop, action);
    }

    fn apply_gamepad_axes(&mut self) {
        let Some(gamepad_id) = self.active_gamepad else {
            return;
        };
        if self.in_game_inputs_locked() {
            return;
        }
        let Some(camera) = &mut self.camera else {
            return;
        };
        let AppScreen::InGame(session) = &mut self.app.screen else {
            return;
        };
        if session.chat().is_open() {
            return;
        }
        let gamepad = self.gilrs.gamepad(gamepad_id);
        let turn_x = gamepad.value(Axis::RightStickX);
        let turn_y = gamepad.value(Axis::RightStickY);
        if turn_x.abs() >= 0.2 || turn_y.abs() >= 0.2 {
            camera.turn(f64::from(turn_x) * 6.0, f64::from(turn_y) * 6.0);
        }

        let move_x = gamepad.value(Axis::LeftStickX);
        let move_y = gamepad.value(Axis::LeftStickY);
        let movement = if move_y <= -0.6 {
            Some(CameraMove::Forward)
        } else if move_y >= 0.6 {
            Some(CameraMove::Backward)
        } else if move_x <= -0.6 {
            Some(CameraMove::Left)
        } else if move_x >= 0.6 {
            Some(CameraMove::Right)
        } else {
            None
        };
        let Some(movement) = movement else {
            return;
        };
        if self.frame_index % 8 != 0 {
            return;
        }
        let direction = camera.direction(movement);
        let _ = session.move_player(direction);
        self.render_bridge.sync_world(session.world().voxels());
        camera.set_position(session.player_position());
    }

    fn apply_pause_menu_action(
        &mut self,
        event_loop: &ActiveEventLoop,
        action: PauseMenuAction,
    ) {
        match action {
            PauseMenuAction::None => {}
            PauseMenuAction::Resume => {
                self.pause_menu_visible = false;
            }
            PauseMenuAction::HostGame => {
                self.app.host_current_session();
                self.pause_menu_visible = false;
            }
            PauseMenuAction::ReturnToMenu => {
                self.pause_menu_visible = false;
                self.apply_input_action(event_loop, InputAction::ReturnToMenu);
            }
            PauseMenuAction::ExitGame => {
                self.pause_menu_visible = false;
                self.apply_input_action(event_loop, InputAction::Exit);
            }
        }
    }

    fn in_game_inputs_locked(&self) -> bool {
        self.pause_menu_visible
    }

    fn apply_input_action(&mut self, event_loop: &ActiveEventLoop, action: InputAction) {
        if self.pause_menu_visible {
            match action {
                InputAction::TogglePauseMenu
                | InputAction::None
                | InputAction::Activate
                | InputAction::Exit
                | InputAction::MenuNext
                | InputAction::MenuPrev => {}
                InputAction::Move(_)
                | InputAction::BreakTarget
                | InputAction::InteractTarget
                | InputAction::SelectQuickbar(_)
                | InputAction::QuickbarNext
                | InputAction::QuickbarPrevious
                | InputAction::OpenChat
                | InputAction::ToggleScriptEditor => return,
                _ => {}
            }
        }
        match action {
            InputAction::None => return,
            InputAction::MenuNext => {
                if let AppScreen::StartMenu(menu) = &mut self.app.screen {
                    menu.move_next();
                }
            }
            InputAction::MenuPrev => {
                if let AppScreen::StartMenu(menu) = &mut self.app.screen {
                    menu.move_prev();
                }
            }
            InputAction::MenuModeNext => {
                if let AppScreen::StartMenu(menu) = &mut self.app.screen {
                    menu.cycle_mode_next();
                }
            }
            InputAction::MenuModePrev => {
                if let AppScreen::StartMenu(menu) = &mut self.app.screen {
                    menu.cycle_mode_prev();
                }
            }
            InputAction::Activate => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.close_chat();
                } else {
                    self.app.activate_menu_selection();
                    self.reset_scene_upload();
                }
            }
            InputAction::OpenChat => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.open_chat();
                }
            }
            InputAction::ToggleScriptEditor => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    if session.script_editor().is_some() {
                        session.close_script_editor();
                    } else if let Some(target) = session.target() {
                        let _ = session.interact_target();
                        if session.target() != Some(target) && session.script_editor().is_none() {
                            session.apply_probe(crate::ingame::InteractionProbeResult {
                                hit: Some(target),
                            });
                        }
                    }
                }
            }
            InputAction::Move(movement) => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    let direction = self
                        .camera
                        .map(|camera| camera.direction(movement))
                        .unwrap_or_else(|| {
                            CameraState::from_spawn(session.player_position()).direction(movement)
                        });
                    let _ = session.move_player(direction);
                    self.render_bridge.sync_world(session.world().voxels());
                }
                if let (Some(camera), AppScreen::InGame(session)) =
                    (&mut self.camera, &self.app.screen)
                {
                    camera.set_position(session.player_position());
                }
            }
            InputAction::SelectQuickbar(slot) => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.select_slot(slot);
                }
            }
            InputAction::QuickbarPrevious => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.cycle_slot(-1);
                }
            }
            InputAction::QuickbarNext => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.cycle_slot(1);
                }
            }
            InputAction::BreakTarget => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    let _ = session.break_target();
                    self.render_bridge.sync_world(session.world().voxels());
                }
            }
            InputAction::InteractTarget => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    let _ = session.interact_target();
                    self.render_bridge.sync_world(session.world().voxels());
                }
            }
            InputAction::TogglePauseMenu => {
                if matches!(self.app.screen, AppScreen::InGame(_)) {
                    self.pause_menu_visible = !self.pause_menu_visible;
                    if let Some(window) = &self.window {
                        window.request_redraw();
                    }
                }
            }
            InputAction::ReturnToMenu => {
                self.close_remote_session();
                let thumbnail = self.capture_save_thumbnail();
                self.app
                    .return_to_start_menu_with_thumbnail(thumbnail.as_deref());
                self.reset_scene_upload();
            }
            InputAction::Exit => {
                self.close_remote_session();
                let thumbnail = self.capture_save_thumbnail();
                self.app.prepare_exit_with_thumbnail(thumbnail.as_deref());
                event_loop.exit();
            }
        }
        self.update_window_title();
    }

    pub fn run(self) -> Result<(), winit::error::EventLoopError> {
        let event_loop = EventLoop::new()?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let mut runtime = self;
        event_loop.run_app(&mut runtime)
    }

    fn update_window_title(&self) {
        let Some(window) = &self.window else {
            return;
        };

        let title = match &self.app.screen {
            AppScreen::StartMenu(menu) => {
                let strings = &self.app.localizer.strings().menu;
                let language_label = self.current_language_label();
                format!(
                    "{} — {} — {} — {}",
                    strings.title,
                    menu.selected().label(strings),
                    menu.selected_mode()
                        .label(&self.app.localizer.strings().game_mode),
                    language_label
                )
            }
            AppScreen::Loading(session) => {
                let strings = &self.app.localizer.strings().loading;
                let state = session.state();
                format!(
                    "{} — {} {}/{}",
                    strings.title,
                    state.label(
                        &strings.generate_world,
                        &strings.open_host,
                        &strings.connect_server,
                        &strings.sync_world,
                    ),
                    state.completed_steps(),
                    state.total_steps()
                )
            }
            AppScreen::RemoteLoading(state) => {
                let strings = &self.app.localizer.strings().loading;
                let loading = state.state();
                format!(
                    "{} — {} {}/{}",
                    strings.title,
                    loading.label(
                        &strings.generate_world,
                        &strings.open_host,
                        &strings.connect_server,
                        &strings.sync_world,
                    ),
                    loading.completed_steps(),
                    loading.total_steps()
                )
            }
            AppScreen::InGame(session) => {
                format!(
                    "{} — {} — {}",
                    self.app.localizer.strings().menu.title,
                    session.active_planet().name,
                    session
                        .game_mode()
                        .label(&self.app.localizer.strings().game_mode),
                )
            }
            AppScreen::Settings(_) => {
                let strings = &self.app.localizer.strings().settings;
                format!("{} — {}", strings.title, self.current_language_label())
            }
            AppScreen::Exiting => self.app.localizer.strings().menu.title.clone(),
        };
        window.set_title(&title);
    }

    fn current_language_label(&self) -> &str {
        self.app
            .localizer
            .language_label(self.app.localizer.language())
    }

    fn frame_interval(&self) -> Option<Duration> {
        fps_cap_interval(self.app.settings.fps_cap)
    }

    fn schedule_next_redraw(&mut self, event_loop: &ActiveEventLoop) {
        let Some(window) = &self.window else {
            return;
        };
        if let Some(frame_interval) = self.frame_interval() {
            let next_redraw_at = Instant::now() + frame_interval;
            self.next_redraw_at = Some(next_redraw_at);
            event_loop.set_control_flow(ControlFlow::WaitUntil(next_redraw_at));
            return;
        }
        self.next_redraw_at = None;
        event_loop.set_control_flow(ControlFlow::Poll);
        window.request_redraw();
    }

    fn reset_scene_upload(&mut self) {
        self.render_bridge = RenderBridge::new();
        self.camera = None;
        self.save_thumbnail = None;
        self.scene_uploaded = false;
        self.pause_menu_visible = false;
    }

    fn close_remote_session(&mut self) {
        if let Some(remote_session) = self.remote_session.take() {
            remote_session.close();
        }
    }

    fn return_to_menu_with_network_error(&mut self, message: String) {
        self.close_remote_session();
        self.app.return_to_start_menu();
        self.reset_scene_upload();
        if let AppScreen::StartMenu(menu) = &mut self.app.screen {
            menu.set_network_error(message);
        }
    }

    fn apply_remote_frame(&mut self, frame: cosmos_net::ServerFrame) {
        if !matches!(self.app.screen, AppScreen::InGame(_)) {
            self.app.enter_remote_game(GameMode::Survival);
            self.reset_scene_upload();
        }
        let AppScreen::InGame(session) = &mut self.app.screen else {
            panic!("remote frame requires in-game session");
        };
        session.set_world_tick(frame.tick.0);
        for routed in frame.into_routed_packets() {
            session.apply_server_packet(&routed.packet);
        }
        session.finalize_remote_frame();
        self.render_bridge.sync_world(session.world().voxels());
        let position = session.player_position();
        if let Some(camera) = &mut self.camera {
            camera.set_position(position);
        } else {
            self.camera = Some(CameraState::from_spawn(position));
        }
        self.app.complete_remote_loading();
        self.scene_uploaded = true;
    }

    fn flush_remote_client_packets(&mut self) {
        let Some(remote_session) = self.remote_session.as_ref() else {
            return;
        };
        let AppScreen::InGame(session) = &mut self.app.screen else {
            return;
        };
        for packet in session.drain_client_packets() {
            remote_session.send(packet);
        }
    }

    fn poll_remote_session(&mut self) {
        if self.app.remote_loading_launch().is_some() && self.remote_session.is_none() {
            let launch = self
                .app
                .remote_loading_launch()
                .expect("remote loading screen requires launch config");
            let remote_session =
                RemoteSessionController::spawn(self.app.local_identity.secret_bytes(), launch)
                    .unwrap_or_else(|error| panic!("spawn remote session controller: {error}"));
            self.remote_session = Some(remote_session);
            self.app.set_remote_loading_phase(LoadingPhase::ConnectServer);
            self.update_window_title();
        }

        loop {
            let event = self.remote_session.as_ref().and_then(RemoteSessionController::try_recv);
            let Some(event) = event else {
                break;
            };
            match event {
                RemoteEvent::Connected => {
                    self.app.set_remote_loading_phase(LoadingPhase::SyncWorld);
                }
                RemoteEvent::Frame(frame) => self.apply_remote_frame(frame),
                RemoteEvent::Failed(message) => {
                    self.return_to_menu_with_network_error(message);
                    break;
                }
                RemoteEvent::Closed => {
                    self.return_to_menu_with_network_error("connection closed".to_owned());
                    break;
                }
            }
        }

        if self.app.remote_session_active() {
            self.flush_remote_client_packets();
        } else if !matches!(self.app.screen, AppScreen::RemoteLoading(_)) {
            self.close_remote_session();
        }
    }

    fn push_session_toasts(&mut self, now: Instant) {
        let Some(egui) = &mut self.egui else {
            return;
        };
        let AppScreen::InGame(session) = &mut self.app.screen else {
            return;
        };
        for toast in session.drain_toasts() {
            egui.toasts.push(ActiveToast {
                toast,
                created_at: now,
            });
        }
    }

    fn prune_toasts(&mut self, now: Instant) {
        let Some(egui) = &mut self.egui else {
            return;
        };
        egui.toasts
            .retain(|toast| now.duration_since(toast.created_at) < TOAST_VISIBLE_DURATION);
    }

    fn sync_chat_message_times(&mut self, now: Instant) {
        let Some(egui) = &mut self.egui else {
            return;
        };
        let history_len = match &self.app.screen {
            AppScreen::InGame(session) => session.chat().history().len(),
            _ => {
                egui.chat_message_times.clear();
                return;
            }
        };
        egui.chat_message_times.truncate(history_len);
        if egui.chat_message_times.len() < history_len {
            egui.chat_message_times.resize(history_len, now);
        }
    }

    fn sync_ingame_state(&mut self) {
        if !matches!(self.app.screen, AppScreen::InGame(_)) {
            if self.scene_uploaded {
                self.reset_scene_upload();
            }
            return;
        }
        if self.scene_uploaded {
            return;
        }
        if let AppScreen::InGame(session) = &self.app.screen {
            self.render_bridge.sync_world(session.world().voxels());
            self.camera = Some(CameraState::from_spawn(session.player_position()));
            self.scene_uploaded = true;
        }
    }

    fn capture_save_thumbnail(&mut self) -> Option<Vec<u8>> {
        let AppScreen::InGame(session) = &self.app.screen else {
            return None;
        };
        let gpu = self
            .gpu
            .as_ref()
            .expect("in-game thumbnail capture requires an initialized GPU");
        let camera = self
            .camera
            .unwrap_or_else(|| CameraState::from_spawn(session.player_position()));
        let mut presenter = cosmos_render::ComputePresenter::new(
            &gpu.device,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            320,
            180,
        );
        presenter.set_overlay_state(self.frame_index, 0, 1);
        presenter.set_camera_origin(
            i32::try_from(camera.position.x).expect("camera x overflowed i32"),
            i32::try_from(camera.position.y).expect("camera y overflowed i32"),
            i32::try_from(camera.position.z).expect("camera z overflowed i32"),
        );
        presenter.set_camera_angles(camera.yaw_radians, camera.pitch_radians);
        presenter.set_camera_fov_degrees(self.app.settings.gameplay.camera_fov_degrees);
        presenter.upload_scene_words(&gpu.device, &gpu.queue, self.render_bridge.payload_words());
        let preset = if self.render_bridge.uploaded_chunk_count() > 0
            && self.render_bridge.uploaded_word_count() > 0
        {
            1
        } else {
            0
        };
        let frame = presenter.render_to_rgb(&gpu.device, &gpu.queue, preset);
        let mut jpeg = Vec::new();
        let mut encoder = JpegEncoder::new(&mut jpeg);
        encoder
            .encode(
                &frame.rgb,
                frame.width,
                frame.height,
                image::ColorType::Rgb8.into(),
            )
            .expect("encode save thumbnail");
        Some(jpeg)
    }

    fn sync_save_thumbnail_texture(&mut self, ctx: &egui::Context) {
        let selected_thumbnail_path = match &self.app.screen {
            AppScreen::StartMenu(menu) => menu
                .selected_save()
                .map(|save| save::save_thumbnail_path(&save.save_dir)),
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => None,
        };
        let Some(path) = selected_thumbnail_path else {
            self.save_thumbnail = None;
            return;
        };
        if !path.exists() {
            self.save_thumbnail = None;
            return;
        }
        if self
            .save_thumbnail
            .as_ref()
            .is_some_and(|thumbnail| thumbnail.path == path)
        {
            return;
        }
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|error| panic!("read save thumbnail {}: {error}", path.display()));
        let image = image::load_from_memory(&bytes)
            .unwrap_or_else(|error| panic!("decode save thumbnail {}: {error}", path.display()))
            .to_rgba8();
        let size = [image.width() as usize, image.height() as usize];
        let texture = ctx.load_texture(
            "save-thumbnail",
            egui::ColorImage::from_rgba_unmultiplied(size, image.as_raw()),
            egui::TextureOptions::LINEAR,
        );
        self.save_thumbnail = Some(SaveThumbnailTexture { path, texture });
    }

    fn handle_pressed_key(&mut self, event_loop: &ActiveEventLoop, key: &Key) {
        let pending_binding = match &self.app.screen {
            AppScreen::Settings(state) => state.awaiting_binding,
            AppScreen::StartMenu(_)
            | AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Exiting => None,
        };
        if let Some(PendingBinding::Keyboard(action)) = pending_binding {
            match key {
                Key::Named(NamedKey::Escape) => {
                    if let AppScreen::Settings(state) = &mut self.app.screen {
                        state.awaiting_binding = None;
                    }
                }
                _ => {
                    if let Some(binding) = CharacterBinding::from_key(key) {
                        self.app.rebind_control(action, binding);
                        if let AppScreen::Settings(state) = &mut self.app.screen {
                            state.awaiting_binding = None;
                        }
                    }
                }
            }
            self.update_window_title();
            return;
        }
        if pending_binding.is_some() {
            return;
        }
        if matches!(self.app.screen, AppScreen::InGame(_)) && *key == Key::Named(NamedKey::F3) {
            self.debug_overlay_visible = !self.debug_overlay_visible;
            if let Some(window) = &self.window {
                window.request_redraw();
            }
            return;
        }
        if matches!(self.app.screen, AppScreen::InGame(_)) {
            let handled = match key {
                Key::Named(NamedKey::F1) => {
                    self.hud_overlay.toggle_minimal_hud();
                    true
                }
                Key::Named(NamedKey::F2) => {
                    self.hud_overlay.toggle_build_tools();
                    true
                }
                Key::Named(NamedKey::F4) => {
                    self.hud_overlay.toggle_achievements();
                    true
                }
                Key::Named(NamedKey::F5) => {
                    self.hud_overlay.toggle_players();
                    true
                }
                _ => false,
            };
            if handled {
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
                return;
            }
        }

        let action = match &self.app.screen {
            AppScreen::StartMenu(_) => match key {
                Key::Named(NamedKey::ArrowDown) => InputAction::MenuNext,
                Key::Named(NamedKey::ArrowUp) => InputAction::MenuPrev,
                Key::Named(NamedKey::ArrowRight) => InputAction::MenuModeNext,
                Key::Named(NamedKey::ArrowLeft) => InputAction::MenuModePrev,
                Key::Named(NamedKey::Enter) => InputAction::Activate,
                Key::Named(NamedKey::Escape) => InputAction::Exit,
                _ => InputAction::None,
            },
            AppScreen::Loading(_) | AppScreen::RemoteLoading(_) => InputAction::None,
            AppScreen::InGame(session) => match key {
                Key::Named(NamedKey::Escape) if session.chat().is_open() => InputAction::Activate,
                Key::Named(NamedKey::Escape) => InputAction::TogglePauseMenu,
                _ if self
                    .app
                    .settings
                    .controls
                    .binding(BindingAction::OpenChat)
                    .matches(key)
                    && !session.chat().is_open() =>
                {
                    InputAction::OpenChat
                }
                _ if self
                    .app
                    .settings
                    .controls
                    .binding(BindingAction::ToggleScriptEditor)
                    .matches(key)
                    && !session.chat().is_open() =>
                {
                    InputAction::ToggleScriptEditor
                }
                _ if self
                    .app
                    .settings
                    .controls
                    .binding(BindingAction::MoveForward)
                    .matches(key)
                    && !session.chat().is_open() =>
                {
                    InputAction::Move(CameraMove::Forward)
                }
                _ if self
                    .app
                    .settings
                    .controls
                    .binding(BindingAction::MoveBackward)
                    .matches(key)
                    && !session.chat().is_open() =>
                {
                    InputAction::Move(CameraMove::Backward)
                }
                _ if self
                    .app
                    .settings
                    .controls
                    .binding(BindingAction::MoveLeft)
                    .matches(key)
                    && !session.chat().is_open() =>
                {
                    InputAction::Move(CameraMove::Left)
                }
                _ if self
                    .app
                    .settings
                    .controls
                    .binding(BindingAction::MoveRight)
                    .matches(key)
                    && !session.chat().is_open() =>
                {
                    InputAction::Move(CameraMove::Right)
                }
                Key::Character(text) if !session.chat().is_open() && text == "1" => {
                    InputAction::SelectQuickbar(0)
                }
                Key::Character(text) if !session.chat().is_open() && text == "2" => {
                    InputAction::SelectQuickbar(1)
                }
                Key::Character(text) if !session.chat().is_open() && text == "3" => {
                    InputAction::SelectQuickbar(2)
                }
                Key::Character(text) if !session.chat().is_open() && text == "4" => {
                    InputAction::SelectQuickbar(3)
                }
                Key::Character(text) if !session.chat().is_open() && text == "5" => {
                    InputAction::SelectQuickbar(4)
                }
                Key::Character(text) if !session.chat().is_open() && text == "6" => {
                    InputAction::SelectQuickbar(5)
                }
                Key::Character(text) if !session.chat().is_open() && text == "7" => {
                    InputAction::SelectQuickbar(6)
                }
                Key::Character(text) if !session.chat().is_open() && text == "8" => {
                    InputAction::SelectQuickbar(7)
                }
                Key::Character(text) if !session.chat().is_open() && text == "9" => {
                    InputAction::SelectQuickbar(8)
                }
                _ => InputAction::None,
            },
            AppScreen::Settings(_) => match key {
                Key::Named(NamedKey::Enter) | Key::Named(NamedKey::Escape) => {
                    InputAction::ReturnToMenu
                }
                _ => InputAction::None,
            },
            AppScreen::Exiting => InputAction::Exit,
        };

        self.apply_input_action(event_loop, action);
    }

    fn shell_metrics(&self) -> (u32, u32) {
        match &self.app.screen {
            AppScreen::StartMenu(menu) => {
                (menu.selected() as u32, crate::menu::StartMenuState::ITEMS.len() as u32)
            }
            AppScreen::Loading(session) => {
                let state = session.state();
                (state.completed_steps() as u32, state.total_steps() as u32)
            }
            AppScreen::RemoteLoading(state) => {
                let loading = state.state();
                (loading.completed_steps() as u32, loading.total_steps() as u32)
            }
            AppScreen::Settings(_) => match self.app.localizer.language() {
                Language::English => (0, 4),
                Language::Japanese => (1, 4),
                Language::SimplifiedChinese => (2, 4),
                Language::Korean => (3, 4),
            },
            AppScreen::InGame(_) | AppScreen::Exiting => (0, 1),
        }
    }

    fn render_frame(&mut self, event_loop: &ActiveEventLoop) {
        let frame_started_at = Instant::now();
        if let Some(last_frame_started_at) = self.last_frame_started_at {
            let frame_time = frame_started_at
                .duration_since(last_frame_started_at)
                .as_secs_f32();
            if frame_time > 0.0 {
                let instantaneous_fps = 1.0 / frame_time;
                self.smoothed_fps = if self.smoothed_fps == 0.0 {
                    instantaneous_fps
                } else {
                    self.smoothed_fps.mul_add(0.9, instantaneous_fps * 0.1)
                };
            }
        }
        self.last_frame_started_at = Some(frame_started_at);
        self.frame_index = self.frame_index.wrapping_add(1);
        self.poll_gamepad(event_loop);

        self.poll_remote_session();

        if matches!(
            self.app.screen,
            AppScreen::Loading(_) | AppScreen::RemoteLoading(_)
        ) {
            let _ = self.app.render_preset();
            self.sync_ingame_state();
            self.update_window_title();
        }

        self.push_session_toasts(frame_started_at);
        self.prune_toasts(frame_started_at);
        self.sync_chat_message_times(frame_started_at);
        if let Some(thumbnail_ctx) = self
            .egui
            .as_ref()
            .map(|egui_runtime| egui_runtime.ctx.clone())
        {
            self.sync_save_thumbnail_texture(&thumbnail_ctx);
        }

        let preset = match &mut self.app.screen {
            AppScreen::StartMenu(_) => 3,
            AppScreen::Loading(_) | AppScreen::RemoteLoading(_) => 4,
            AppScreen::InGame(_)
                if self.render_bridge.uploaded_chunk_count() > 0
                    && self.render_bridge.uploaded_word_count() > 0 =>
            {
                1
            }
            AppScreen::InGame(_) => 0,
            AppScreen::Settings(_) => 5,
            AppScreen::Exiting => {
                event_loop.exit();
                0
            }
        };

        let (value, value_max) = self.shell_metrics();
        let scene_words = if matches!(self.app.screen, AppScreen::InGame(_)) {
            self.render_bridge.payload_words().to_vec()
        } else {
            Vec::new()
        };

        let Some(gpu) = &mut self.gpu else {
            return;
        };
        gpu.set_vsync_enabled(self.app.settings.vsync_enabled)
            .expect("reconfigure present mode from app settings");
        gpu.set_render_scale(self.app.settings.render_scale);
        gpu.presenter
            .set_overlay_state(self.frame_index, value, value_max);
        if let (Some(camera), AppScreen::InGame(session)) = (&mut self.camera, &self.app.screen) {
            camera.set_position(session.player_position());
        }
        if let Some(camera) = self.camera {
            gpu.presenter.set_camera_origin(
                i32::try_from(camera.position.x).expect("camera x overflowed i32"),
                i32::try_from(camera.position.y).expect("camera y overflowed i32"),
                i32::try_from(camera.position.z).expect("camera z overflowed i32"),
            );
            gpu.presenter
                .set_camera_angles(camera.yaw_radians, camera.pitch_radians);
        }
        gpu.presenter
            .set_camera_fov_degrees(self.app.settings.gameplay.camera_fov_degrees);
        let world_tick = match &self.app.screen {
            AppScreen::InGame(session) => session.world_tick(),
            _ => 0,
        };
        let sun_dir = sun_direction_from_tick(world_tick);
        gpu.presenter
            .set_sun_direction(sun_dir[0], sun_dir[1], sun_dir[2]);
        gpu.presenter
            .upload_scene_words(&gpu.device, &gpu.queue, &scene_words);

        let Some(frame) = gpu.acquire_surface_frame() else {
            return;
        };
        let probe = gpu.render_compute_to_surface(&frame, preset);
        if let AppScreen::InGame(session) = &mut self.app.screen {
            session.apply_probe(self.render_bridge.decode_probe(probe));
            if session.tick_world() {
                self.render_bridge.sync_world(session.world().voxels());
            }
        }

        let mut pause_action = PauseMenuAction::None;
        if let (Some(window), Some(egui_runtime)) = (&self.window, &mut self.egui) {
            let raw_input = egui_runtime.state.take_egui_input(window);
            let visible_toasts = egui_runtime
                .toasts
                .iter()
                .map(|toast| VisibleToast {
                    toast: toast.toast.clone(),
                    alpha: toast_alpha(frame_started_at.duration_since(toast.created_at)),
                })
                .collect::<Vec<_>>();
            let chat_message_ages = egui_runtime
                .chat_message_times
                .iter()
                .map(|created_at| frame_started_at.duration_since(*created_at))
                .collect::<Vec<_>>();
            let full_output = {
                let app = &mut self.app;
                let hud_overlay = &mut self.hud_overlay;
                let camera = self.camera;
                let pause_menu_visible = self.pause_menu_visible;
                let frame_index = self.frame_index;
                let debug_overlay_visible = self.debug_overlay_visible;
                let smoothed_fps = self.smoothed_fps;
                let save_thumbnail = self
                    .save_thumbnail
                    .as_ref()
                    .map(|thumbnail| thumbnail.texture.clone());
                let pause_action_slot = &mut pause_action;
                egui_runtime.ctx.run(raw_input, |ctx| {
                    let outcome = draw_screen_ui(
                        ctx,
                        app,
                        camera,
                        debug_overlay_visible,
                        hud_overlay,
                        pause_menu_visible,
                        smoothed_fps,
                        &visible_toasts,
                        &chat_message_ages,
                        frame_index,
                        save_thumbnail.as_ref(),
                    );
                    *pause_action_slot = outcome.pause_action;
                })
            };
            let clipped_primitives = egui_runtime
                .ctx
                .tessellate(full_output.shapes, full_output.pixels_per_point);
            for (id, image_delta) in &full_output.textures_delta.set {
                egui_runtime
                    .renderer
                    .update_texture(&gpu.device, &gpu.queue, *id, image_delta);
            }
            let screen_descriptor = ScreenDescriptor {
                size_in_pixels: [gpu.surface_config.width, gpu.surface_config.height],
                pixels_per_point: full_output.pixels_per_point,
            };
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("egui encoder"),
                });
            let extra = egui_runtime.renderer.update_buffers(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &clipped_primitives,
                &screen_descriptor,
            );
            {
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let mut render_pass = encoder
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("egui render pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                    })
                    .forget_lifetime();
                egui_runtime.renderer.render(
                    &mut render_pass,
                    &clipped_primitives,
                    &screen_descriptor,
                );
            }
            gpu.queue.submit(extra);
            gpu.queue.submit(Some(encoder.finish()));
            for id in &full_output.textures_delta.free {
                egui_runtime.renderer.free_texture(id);
            }
            egui_runtime
                .state
                .handle_platform_output(window, full_output.platform_output);
        }

        frame.present();
        self.apply_pause_menu_action(event_loop, pause_action);
        self.update_window_title();
    }
}
impl ApplicationHandler for ClientRuntime {
    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        let DeviceEvent::MouseMotion { delta } = event else {
            return;
        };
        if self.in_game_inputs_locked() {
            return;
        }
        let (Some(camera), AppScreen::InGame(session)) = (&mut self.camera, &mut self.app.screen)
        else {
            return;
        };
        if session.chat().is_open() {
            return;
        }
        camera.turn_with_profile(
            delta.0,
            delta.1,
            self.app.settings.look.mouse_sensitivity,
            self.app.settings.look.invert_y,
        );
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        self.app.set_language(Language::English);

        let attrs =
            WindowAttributes::default().with_title(self.app.localizer.strings().menu.title.clone());
        let window = event_loop
            .create_window(attrs)
            .expect("failed to create window");
        let window_id = window.id();

        let gpu = self
            .runtime
            .block_on(GpuContext::new(window))
            .expect("failed to initialize gpu context");

        let egui_ctx = egui::Context::default();
        if let Some(japanese_font) = load_japanese_font() {
            let mut fonts = FontDefinitions::default();
            fonts.font_data.insert(
                "japanese-ui".into(),
                std::sync::Arc::new(FontData::from_owned(japanese_font)),
            );
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "japanese-ui".into());
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .insert(0, "japanese-ui".into());
            egui_ctx.set_fonts(fonts);
        }
        crate::ui::visuals::apply_game_theme(&egui_ctx);
        let egui_state = EguiState::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            gpu.surface_window.as_ref(),
            Some(gpu.surface_window.scale_factor() as f32),
            gpu.surface_window.theme(),
            None,
        );
        let egui_renderer = Renderer::new(
            &gpu.device,
            gpu.surface_config.format,
            RendererOptions::default(),
        );

        let window = gpu.surface_window.clone();
        self.window_id = Some(window_id);
        self.gpu = Some(gpu);
        self.egui = Some(EguiRuntime {
            ctx: egui_ctx,
            state: egui_state,
            renderer: egui_renderer,
            toasts: Vec::new(),
            chat_message_times: Vec::new(),
        });
        self.window = Some(window);
        self.update_window_title();
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if Some(window_id) != self.window_id {
            return;
        }

        let egui_response =
            if let (Some(window), Some(egui_runtime)) = (&self.window, &mut self.egui) {
                let response = egui_runtime.state.on_window_event(window, &event);
                if response.repaint {
                    window.request_redraw();
                }
                response.consumed
            } else {
                false
            };

        match event {
            WindowEvent::CloseRequested => {
                let thumbnail = self.capture_save_thumbnail();
                self.app.prepare_exit_with_thumbnail(thumbnail.as_deref());
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !egui_response => {
                if self.in_game_inputs_locked() {
                    return;
                }
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    if session.chat().is_open() {
                        return;
                    }
                    let direction = match delta {
                        MouseScrollDelta::LineDelta(_, y) if y > 0.0 => -1,
                        MouseScrollDelta::LineDelta(_, y) if y < 0.0 => 1,
                        MouseScrollDelta::PixelDelta(delta) if delta.y > 0.0 => -1,
                        MouseScrollDelta::PixelDelta(delta) if delta.y < 0.0 => 1,
                        _ => 0,
                    };
                    if direction != 0 {
                        session.cycle_slot(direction);
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed && !egui_response {
                    self.handle_pressed_key(event_loop, &event.logical_key);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button,
                ..
            } if !egui_response => {
                if self.in_game_inputs_locked() {
                    return;
                }
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    if session.chat().is_open() {
                        return;
                    }
                    match button {
                        MouseButton::Left => {
                            let _ = session.break_target();
                            self.render_bridge.sync_world(session.world().voxels());
                        }
                        MouseButton::Right => {
                            let _ = session.interact_target();
                            self.render_bridge.sync_world(session.world().voxels());
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame(event_loop);
                self.schedule_next_redraw(event_loop);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        let Some(next_redraw_at) = self.next_redraw_at else {
            return;
        };
        if Instant::now() < next_redraw_at {
            return;
        }
        self.next_redraw_at = None;
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fps_cap_interval;
    use std::time::Duration;

    #[test]
    fn fps_cap_interval_is_none_when_uncapped() {
        assert_eq!(fps_cap_interval(None), None);
    }

    #[test]
    fn fps_cap_interval_matches_requested_rate() {
        assert_eq!(
            fps_cap_interval(Some(60)),
            Some(Duration::from_secs_f64(1.0 / 60.0))
        );
        assert_eq!(
            fps_cap_interval(Some(120)),
            Some(Duration::from_secs_f64(1.0 / 120.0))
        );
    }
}
