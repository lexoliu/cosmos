use egui::text::{LayoutJob, TextFormat};
use egui::{
    Align2, Color32, FontData, FontDefinitions, FontFamily, FontId, RichText, TextureHandle,
};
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
use crate::interaction::{
    AchievementMenuViewModel, AchievementToastViewModel, BrushShape, BuildBrush, ChatMessageKind,
    MachinePanelViewModel, MirrorPlane, SurvivalHudViewModel, WarningOverlayKind,
    WarningOverlayViewModel,
};
use crate::loading::{LoadingPhase, LoadingState};
use crate::menu::DEFAULT_HOST_PORT;
use crate::menu_view::{LoadingViewModel, StartMenuItemViewModel, StartMenuViewModel};
use crate::network_session::{RemoteEvent, RemoteSessionController};
use crate::render_bridge::RenderBridge;
use crate::save;
use crate::scripting::ScriptMessageKind;
use crate::settings::{
    BindingAction, CharacterBinding, CrosshairStyle, GamepadBindingAction, GamepadButtonBinding,
    GraphicsQuality, PendingBinding,
};
use cosmos_core::script::ScriptLanguage;
use cosmos_render::{GpuContext, MAX_CAMERA_FOV_DEGREES, MIN_CAMERA_FOV_DEGREES, RenderScale};

struct ActiveToast {
    toast: AchievementToastViewModel,
    created_frame: u32,
}

struct EguiRuntime {
    ctx: egui::Context,
    state: EguiState,
    renderer: Renderer,
    toasts: Vec<ActiveToast>,
}

struct SaveThumbnailTexture {
    path: std::path::PathBuf,
    texture: TextureHandle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ChatUiAction {
    Whisper(String),
    ToggleMute(String),
}

fn fps_cap_interval(fps_cap: Option<u16>) -> Option<Duration> {
    fps_cap.map(|fps| Duration::from_secs_f64(1.0 / f64::from(fps)))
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

    fn apply_input_action(&mut self, event_loop: &ActiveEventLoop, action: InputAction) {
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

    fn push_session_toasts(&mut self) {
        let Some(egui) = &mut self.egui else {
            return;
        };
        let AppScreen::InGame(session) = &mut self.app.screen else {
            return;
        };
        for toast in session.drain_toasts() {
            egui.toasts.push(ActiveToast {
                toast,
                created_frame: self.frame_index,
            });
        }
    }

    fn prune_toasts(&mut self) {
        let Some(egui) = &mut self.egui else {
            return;
        };
        egui.toasts
            .retain(|toast| self.frame_index.saturating_sub(toast.created_frame) <= 300);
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
                Key::Named(NamedKey::Escape) => InputAction::ReturnToMenu,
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

        self.push_session_toasts();
        self.prune_toasts();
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

        if let (Some(window), Some(egui_runtime)) = (&self.window, &mut self.egui) {
            let raw_input = egui_runtime.state.take_egui_input(window);
            let visible_toasts = egui_runtime
                .toasts
                .iter()
                .map(|toast| toast.toast.clone())
                .collect::<Vec<_>>();
            let full_output = {
                let app = &mut self.app;
                let frame_index = self.frame_index;
                let debug_overlay_visible = self.debug_overlay_visible;
                let smoothed_fps = self.smoothed_fps;
                let save_thumbnail = self
                    .save_thumbnail
                    .as_ref()
                    .map(|thumbnail| thumbnail.texture.clone());
                egui_runtime.ctx.run(raw_input, |ctx| {
                    draw_screen_ui(
                        ctx,
                        app,
                        self.camera,
                        debug_overlay_visible,
                        smoothed_fps,
                        &visible_toasts,
                        frame_index,
                        save_thumbnail.as_ref(),
                    );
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
        self.update_window_title();
    }
}

fn load_japanese_font() -> Option<Vec<u8>> {
    let mut db = fontdb::Database::new();
    db.load_system_fonts();
    let face_id = db.query(&fontdb::Query {
        families: &[fontdb::Family::Name("Hiragino Sans GB")],
        weight: fontdb::Weight::NORMAL,
        stretch: fontdb::Stretch::Normal,
        style: fontdb::Style::Normal,
    })?;
    db.with_face_data(face_id, |data: &[u8], _| data.to_vec())
}

fn chat_color(kind: &ChatMessageKind) -> Color32 {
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

fn draw_player_chat_action_label(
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

fn draw_warning_overlay(
    ctx: &egui::Context,
    warning_overlay: &WarningOverlayViewModel,
    frame_index: u32,
) {
    if warning_overlay.entries.is_empty() {
        return;
    }
    let pulse = warning_overlay_pulse(frame_index);
    let screen_rect = ctx.content_rect();
    let vignette_thickness = screen_rect.width().min(screen_rect.height()) * 0.08;
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("warning_vignette"),
    ));
    for entry in &warning_overlay.entries {
        let alpha = ((f32::from(entry.strength_percent) / 100.0) * pulse * 120.0).round() as u8;
        let color = warning_overlay_color(entry.kind, alpha);
        painter.rect_filled(
            egui::Rect::from_min_max(
                screen_rect.min,
                egui::pos2(screen_rect.max.x, screen_rect.min.y + vignette_thickness),
            ),
            0.0,
            color,
        );
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(screen_rect.min.x, screen_rect.max.y - vignette_thickness),
                screen_rect.max,
            ),
            0.0,
            color,
        );
        painter.rect_filled(
            egui::Rect::from_min_max(
                screen_rect.min,
                egui::pos2(screen_rect.min.x + vignette_thickness, screen_rect.max.y),
            ),
            0.0,
            color,
        );
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(screen_rect.max.x - vignette_thickness, screen_rect.min.y),
                screen_rect.max,
            ),
            0.0,
            color,
        );
    }
    egui::Area::new("warning_overlay_text".into())
        .anchor(Align2::CENTER_TOP, [0.0, 84.0])
        .show(ctx, |ui| {
            egui::Frame::window(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for entry in &warning_overlay.entries {
                        ui.colored_label(
                            warning_overlay_color(entry.kind, 255),
                            RichText::new(&entry.label).strong(),
                        );
                    }
                });
            });
        });
}

fn warning_overlay_pulse(frame_index: u32) -> f32 {
    0.65 + ((frame_index as f32) * 0.15).sin().abs() * 0.35
}

fn warning_overlay_color(kind: WarningOverlayKind, alpha: u8) -> Color32 {
    match kind {
        WarningOverlayKind::LowHealth => Color32::from_rgba_premultiplied(255, 64, 64, alpha),
        WarningOverlayKind::Freezing => Color32::from_rgba_premultiplied(90, 170, 255, alpha),
        WarningOverlayKind::Overheating => Color32::from_rgba_premultiplied(255, 150, 64, alpha),
        WarningOverlayKind::LowOxygen => Color32::from_rgba_premultiplied(16, 20, 28, alpha),
        WarningOverlayKind::Radiation => Color32::from_rgba_premultiplied(110, 255, 120, alpha),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptHighlightKind {
    Plain,
    Keyword,
    String,
    Comment,
    Number,
    Symbol,
}

fn script_editor_text_format(kind: ScriptHighlightKind) -> TextFormat {
    TextFormat {
        font_id: FontId::monospace(14.0),
        color: match kind {
            ScriptHighlightKind::Plain => Color32::from_rgb(224, 228, 232),
            ScriptHighlightKind::Keyword => Color32::from_rgb(255, 210, 92),
            ScriptHighlightKind::String => Color32::from_rgb(255, 166, 87),
            ScriptHighlightKind::Comment => Color32::from_rgb(120, 196, 124),
            ScriptHighlightKind::Number => Color32::from_rgb(109, 218, 255),
            ScriptHighlightKind::Symbol => Color32::from_rgb(198, 138, 255),
        },
        ..Default::default()
    }
}

fn highlight_script_source(language: ScriptLanguage, source: &str) -> LayoutJob {
    let mut job = LayoutJob::default();
    let mut cursor = 0;
    while cursor < source.len() {
        if let Some(comment_end) = script_comment_end(language, source, cursor) {
            append_script_span(
                &mut job,
                &source[cursor..comment_end],
                ScriptHighlightKind::Comment,
            );
            cursor = comment_end;
            continue;
        }
        let current = source[cursor..]
            .chars()
            .next()
            .expect("highlight cursor must resolve to a character boundary");
        if current == '"' || current == '\'' {
            let string_end = scan_script_string(source, cursor, current);
            append_script_span(
                &mut job,
                &source[cursor..string_end],
                ScriptHighlightKind::String,
            );
            cursor = string_end;
            continue;
        }
        if language == ScriptLanguage::Wasm && current == '$' {
            let symbol_end = scan_wasm_symbol(source, cursor);
            append_script_span(
                &mut job,
                &source[cursor..symbol_end],
                ScriptHighlightKind::Symbol,
            );
            cursor = symbol_end;
            continue;
        }
        if current.is_ascii_digit() {
            let number_end = scan_script_number(source, cursor);
            append_script_span(
                &mut job,
                &source[cursor..number_end],
                ScriptHighlightKind::Number,
            );
            cursor = number_end;
            continue;
        }
        if is_script_identifier_start(current) {
            let ident_end = scan_script_identifier(source, cursor);
            let ident = &source[cursor..ident_end];
            let kind = if script_keywords(language).contains(&ident) {
                ScriptHighlightKind::Keyword
            } else {
                ScriptHighlightKind::Plain
            };
            append_script_span(&mut job, ident, kind);
            cursor = ident_end;
            continue;
        }
        let next = cursor + current.len_utf8();
        append_script_span(&mut job, &source[cursor..next], ScriptHighlightKind::Plain);
        cursor = next;
    }
    job
}

fn append_script_span(job: &mut LayoutJob, text: &str, kind: ScriptHighlightKind) {
    job.append(text, 0.0, script_editor_text_format(kind));
}

fn script_comment_end(language: ScriptLanguage, source: &str, start: usize) -> Option<usize> {
    let remainder = &source[start..];
    let is_comment = match language {
        ScriptLanguage::Python => remainder.starts_with('#'),
        ScriptLanguage::Wasm => remainder.starts_with(";;"),
    };
    is_comment.then(|| scan_line_end(source, start))
}

fn scan_line_end(source: &str, start: usize) -> usize {
    for (offset, ch) in source[start..].char_indices() {
        if ch == '\n' {
            return start + offset;
        }
    }
    source.len()
}

fn scan_script_string(source: &str, start: usize, quote: char) -> usize {
    let mut escaped = false;
    let mut cursor = start + quote.len_utf8();
    while cursor < source.len() {
        let ch = source[cursor..]
            .chars()
            .next()
            .expect("string scanner must stay on a character boundary");
        cursor += ch.len_utf8();
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == quote || ch == '\n' {
            break;
        }
    }
    cursor
}

fn scan_wasm_symbol(source: &str, start: usize) -> usize {
    let mut cursor = start + '$'.len_utf8();
    while cursor < source.len() {
        let ch = source[cursor..]
            .chars()
            .next()
            .expect("symbol scanner must stay on a character boundary");
        if ch.is_whitespace() || matches!(ch, '(' | ')' | '"' | '\'' | ';') {
            break;
        }
        cursor += ch.len_utf8();
    }
    cursor
}

fn scan_script_number(source: &str, start: usize) -> usize {
    let mut cursor = start;
    let mut seen_decimal = false;
    while cursor < source.len() {
        let ch = source[cursor..]
            .chars()
            .next()
            .expect("number scanner must stay on a character boundary");
        if ch.is_ascii_digit() || ch == '_' {
            cursor += ch.len_utf8();
            continue;
        }
        if ch == '.' && !seen_decimal {
            seen_decimal = true;
            cursor += ch.len_utf8();
            continue;
        }
        break;
    }
    cursor
}

fn scan_script_identifier(source: &str, start: usize) -> usize {
    let mut cursor = start;
    while cursor < source.len() {
        let ch = source[cursor..]
            .chars()
            .next()
            .expect("identifier scanner must stay on a character boundary");
        if !is_script_identifier_continue(ch) {
            break;
        }
        cursor += ch.len_utf8();
    }
    cursor
}

fn is_script_identifier_start(ch: char) -> bool {
    ch == '_' || ch.is_ascii_alphabetic()
}

fn is_script_identifier_continue(ch: char) -> bool {
    is_script_identifier_start(ch) || ch.is_ascii_digit()
}

fn script_keywords(language: ScriptLanguage) -> &'static [&'static str] {
    match language {
        ScriptLanguage::Python => &[
            "False", "None", "True", "and", "as", "break", "class", "continue", "def", "elif",
            "else", "for", "from", "if", "import", "in", "is", "lambda", "not", "or", "pass",
            "return", "while", "yield",
        ],
        ScriptLanguage::Wasm => &[
            "call",
            "component",
            "core",
            "data",
            "export",
            "func",
            "i32.const",
            "i64.const",
            "import",
            "instance",
            "memory",
            "module",
            "param",
            "result",
            "type",
        ],
    }
}

fn draw_body_silhouette(
    ctx: &egui::Context,
    body: &crate::interaction::BodySilhouetteViewModel,
    chat_open: bool,
) {
    let bottom_offset = if chat_open { -240.0 } else { -132.0 };
    egui::Area::new("body_silhouette".into())
        .anchor(Align2::LEFT_BOTTOM, [16.0, bottom_offset])
        .show(ctx, |ui| {
            egui::Frame::window(ui.style()).show(ui, |ui| {
                ui.vertical(|ui| {
                    draw_body_part_label(ui, &body.head);
                    ui.horizontal(|ui| {
                        draw_body_part_label(ui, &body.left_arm);
                        draw_body_part_label(ui, &body.torso);
                        draw_body_part_label(ui, &body.right_arm);
                    });
                    ui.horizontal(|ui| {
                        draw_body_part_label(ui, &body.left_leg);
                        ui.add_space(48.0);
                        draw_body_part_label(ui, &body.right_leg);
                    });
                });
            });
        });
}

fn draw_body_part_label(ui: &mut egui::Ui, part: &crate::interaction::BodyPartViewModel) {
    ui.colored_label(
        body_part_color(part.health_value),
        RichText::new(format!("{} {}", part.label, part.health_value)).strong(),
    );
}

fn draw_machine_panel(
    ctx: &egui::Context,
    session: &mut crate::ingame::InGameSession,
    machine_panel: &MachinePanelViewModel,
) {
    let mut open = true;
    let mut next_recipe = machine_panel.selected_recipe_id;
    egui::Window::new(machine_panel.title.clone())
        .default_width(360.0)
        .open(&mut open)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "{}: {}",
                    machine_panel.status_label, machine_panel.status_value
                ));
                ui.separator();
                ui.label(format!(
                    "{}: {}%",
                    machine_panel.progress_label, machine_panel.progress_percent
                ));
            });
            ui.horizontal(|ui| {
                ui.label(format!(
                    "{}: {}%",
                    machine_panel.power_label, machine_panel.power_percent
                ));
                ui.separator();
                ui.label(format!(
                    "{}: {}K",
                    machine_panel.temperature_label, machine_panel.temperature_kelvin
                ));
            });
            egui::ComboBox::from_label(&machine_panel.recipe_label)
                .selected_text(&machine_panel.selected_recipe_name)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut next_recipe, None, &machine_panel.no_recipe_label);
                    for recipe in &machine_panel.recipes {
                        ui.selectable_value(&mut next_recipe, Some(recipe.id), &recipe.name);
                    }
                });
            ui.separator();
            ui.label(RichText::new(&machine_panel.input_label).strong());
            if machine_panel.input_buffer.is_empty() {
                ui.small(&machine_panel.empty_label);
            } else {
                for entry in &machine_panel.input_buffer {
                    draw_machine_buffer_entry(ui, entry);
                }
            }
            ui.separator();
            ui.label(RichText::new(&machine_panel.output_label).strong());
            if machine_panel.output_buffer.is_empty() {
                ui.small(&machine_panel.empty_label);
            } else {
                for entry in &machine_panel.output_buffer {
                    draw_machine_buffer_entry(ui, entry);
                }
            }
            ui.separator();
            ui.small(format!(
                "{}: {}",
                machine_panel.insert_selected_label, machine_panel.selected_item_name
            ));
            if ui
                .add_enabled(
                    machine_panel.can_insert_selected,
                    egui::Button::new(&machine_panel.insert_selected_label),
                )
                .clicked()
            {
                let _ = session.insert_selected_into_machine_panel();
            }
            if ui
                .add_enabled(
                    machine_panel.can_extract_output,
                    egui::Button::new(&machine_panel.extract_output_label),
                )
                .clicked()
            {
                let _ = session.extract_from_machine_panel();
            }
        });
    if next_recipe != machine_panel.selected_recipe_id {
        let _ = session.set_machine_panel_recipe(next_recipe);
    }
    if !open {
        session.close_machine_panel();
    }
}

fn draw_machine_buffer_entry(
    ui: &mut egui::Ui,
    entry: &crate::interaction::MachineBufferEntryViewModel,
) {
    let label = match entry.durability_percent {
        Some(durability_percent) => {
            format!("{} x{} ({}%)", entry.name, entry.count, durability_percent)
        }
        None => format!("{} x{}", entry.name, entry.count),
    };
    ui.small(label);
}

fn body_part_color(health_value: u16) -> Color32 {
    match health_value {
        76..=u16::MAX => Color32::from_rgb(110, 220, 140),
        41..=75 => Color32::from_rgb(255, 214, 102),
        1..=40 => Color32::from_rgb(255, 110, 110),
        0 => Color32::from_rgb(70, 70, 70),
    }
}

fn draw_screen_ui(
    ctx: &egui::Context,
    app: &mut CosmosApp,
    camera: Option<CameraState>,
    debug_overlay_visible: bool,
    smoothed_fps: f32,
    visible_toasts: &[AchievementToastViewModel],
    frame_index: u32,
    save_thumbnail: Option<&TextureHandle>,
) {
    let localizer = app.localizer.clone();
    let local_identity_code = app.local_identity.code();
    let friends = app.friends.clone();
    let can_host_current_session = app.can_host_current_session();
    let host_port_label = localizer.strings().menu.host_port.clone();
    let start_host_label = localizer.strings().menu.start_host.clone();
    let in_game_remote_loading_phase = app.in_game_remote_loading_phase();
    ctx.set_zoom_factor(app.settings.accessibility.ui_scale);
    if matches!(app.screen, AppScreen::StartMenu(_)) {
        draw_start_menu_ui(ctx, app, &localizer, save_thumbnail);
        return;
    }
    if matches!(app.screen, AppScreen::Settings(_)) {
        draw_settings_ui(ctx, app, &localizer);
        return;
    }
    match &mut app.screen {
        AppScreen::Loading(session) => {
            let model = LoadingViewModel::from_state(session.state(), &localizer);
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(80.0);
                    ui.heading(model.title);
                    ui.label(model.label);
                    ui.label(model.progress_text);
                    ui.add(
                        egui::ProgressBar::new(model.progress_fraction)
                            .text(model.spinner.to_string())
                            .desired_width(320.0),
                    );
                });
            });
        }
        AppScreen::RemoteLoading(state) => {
            let model = LoadingViewModel::from_state(state.state(), &localizer);
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(80.0);
                    ui.heading(model.title);
                    ui.label(model.label);
                    ui.label(model.progress_text);
                    ui.add(
                        egui::ProgressBar::new(model.progress_fraction)
                            .text(model.spinner.to_string())
                            .desired_width(320.0),
                    );
                });
            });
        }
        AppScreen::InGame(session) => {
            let hud_strings = &localizer.strings().hud;
            let mut open_host = false;
            let hud = SurvivalHudViewModel::from_session(
                session,
                camera,
                visible_toasts.to_vec(),
                &localizer,
                app.settings.gameplay,
                local_identity_code,
                &friends,
            );
            let debug_overlay = debug_overlay_visible.then(|| {
                crate::interaction::DebugOverlayViewModel::from_session(
                    session,
                    smoothed_fps.round() as u16,
                    hud_strings,
                )
            });
            let machine_panel = MachinePanelViewModel::from_session(session, hud_strings);
            let achievements =
                AchievementMenuViewModel::from_progress(session.achievements(), session.progress());
            draw_warning_overlay(ctx, &hud.warning_overlay, frame_index);
            draw_body_silhouette(ctx, &hud.body_silhouette, session.chat().is_open());

            egui::Area::new("crosshair".into())
                .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    let crosshair = match app.settings.gameplay.crosshair_style {
                        CrosshairStyle::Plus => RichText::new("+").size(24.0).strong(),
                        CrosshairStyle::Dot => RichText::new("•").size(28.0).strong(),
                        CrosshairStyle::Ring => RichText::new("◦").size(28.0).strong(),
                    };
                    ui.label(crosshair);
                });

            if let Some(target_diagnostics) = &hud.target_diagnostics {
                egui::Area::new("target_diagnostics".into())
                    .anchor(Align2::CENTER_CENTER, [0.0, 64.0])
                    .show(ctx, |ui| {
                        egui::Frame::window(ui.style()).show(ui, |ui| {
                            ui.set_min_width(260.0);
                            ui.label(RichText::new(&target_diagnostics.title).strong());
                            for line in &target_diagnostics.lines {
                                ui.small(line);
                            }
                        });
                    });
            }

            egui::TopBottomPanel::top("hud_top")
                .exact_height(64.0)
                .show(ctx, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(format!(
                            "{} {} {}°",
                            hud.compass.title, hud.compass.cardinal, hud.compass.heading_degrees
                        ));
                        for marker in &hud.compass.markers {
                            ui.separator();
                            ui.small(format!("{} {}m", marker.label, marker.distance_voxels));
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(format!("{} {}", hud.health_label, hud.health_value));
                        ui.separator();
                        ui.label(format!("{} {}", hud.hunger_label, hud.hunger_value));
                        ui.separator();
                        ui.label(format!("{} {}", hud.oxygen_label, hud.oxygen_value));
                        ui.separator();
                        ui.label(format!(
                            "{} {}",
                            hud.body_temperature_label, hud.body_temperature_value
                        ));
                        ui.separator();
                        ui.label(format!("{} {}", hud.radiation_label, hud.radiation_value));
                    });
                    ui.small(format!("{}: {}", hud.target.title, hud.target.description));
                    if let Some(next_hint) = &hud.next_hint {
                        ui.small(format!("{}: {}", hud.next_hint_label, next_hint));
                    }
                    if let Some(coordinates) = &hud.coordinates {
                        ui.small(coordinates);
                    }
                    if can_host_current_session {
                        ui.horizontal(|ui| {
                            ui.separator();
                            ui.small(format!("{} {}", host_port_label, DEFAULT_HOST_PORT));
                            if ui.button(&start_host_label).clicked() {
                                open_host = true;
                            }
                        });
                    }
                });

            egui::TopBottomPanel::bottom("hud_bottom")
                .exact_height(if session.chat().is_open() {
                    180.0
                } else {
                    92.0
                })
                .show(ctx, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(&hud.quickbar_label);
                        for slot in &hud.quickbar {
                            ui.vertical(|ui| {
                                let label =
                                    format!("{}:{} x{}", slot.index + 1, slot.label, slot.count);
                                if ui.selectable_label(slot.selected, label).clicked() {
                                    session.select_slot(slot.index);
                                }
                                if let Some(durability_percent) = slot.durability_percent {
                                    ui.add(
                                        egui::ProgressBar::new(
                                            f32::from(durability_percent) / 100.0,
                                        )
                                        .desired_width(88.0)
                                        .text(format!("{}%", durability_percent)),
                                    );
                                }
                            });
                        }
                    });
                    ui.small(format!(
                        "{}: {}",
                        hud.selected_label, hud.selected_item_name
                    ));
                    ui.small(&hud.chat_hint);
                });

            egui::Area::new("build_tools".into())
                .anchor(
                    Align2::RIGHT_BOTTOM,
                    [
                        -196.0,
                        if session.chat().is_open() {
                            -196.0
                        } else {
                            -108.0
                        },
                    ],
                )
                .show(ctx, |ui| {
                    egui::Frame::window(ui.style()).show(ui, |ui| {
                        ui.set_min_width(240.0);
                        ui.label(RichText::new(&hud.build_tools.title).strong());
                        let current = session.build_tool_state();
                        let mut shape = current.brush.shape;
                        let mut primary = current.brush.primary;
                        let mut secondary = current.brush.secondary;
                        ui.label(format!(
                            "{}: {}",
                            hud.build_tools.brush_label, hud.build_tools.brush_value
                        ));
                        ui.horizontal_wrapped(|ui| {
                            ui.radio_value(
                                &mut shape,
                                BrushShape::Point,
                                &hud.build_tools.point_label,
                            );
                            ui.radio_value(
                                &mut shape,
                                BrushShape::Line,
                                &hud.build_tools.line_label,
                            );
                            ui.radio_value(
                                &mut shape,
                                BrushShape::Plane,
                                &hud.build_tools.plane_label,
                            );
                            ui.radio_value(&mut shape, BrushShape::Box, &hud.build_tools.box_label);
                            ui.radio_value(
                                &mut shape,
                                BrushShape::Sphere,
                                &hud.build_tools.sphere_label,
                            );
                            ui.radio_value(
                                &mut shape,
                                BrushShape::Cylinder,
                                &hud.build_tools.cylinder_label,
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label(&hud.build_tools.primary_label);
                            ui.add(egui::DragValue::new(&mut primary).range(1..=8));
                            if matches!(shape, BrushShape::Box | BrushShape::Cylinder) {
                                ui.label(&hud.build_tools.secondary_label);
                                ui.add(egui::DragValue::new(&mut secondary).range(1..=8));
                            }
                        });
                        ui.label(format!(
                            "{}: {}",
                            hud.build_tools.symmetry_label, hud.build_tools.symmetry_value
                        ));
                        ui.horizontal(|ui| {
                            if ui.button(&hud.build_tools.symmetry_off_label).clicked() {
                                session.set_build_symmetry(None);
                            }
                            if let Some(target) = session.target() {
                                if ui.button("X").clicked() {
                                    session.set_build_symmetry(Some(MirrorPlane::X(target.hit.x)));
                                }
                                if ui.button("Y").clicked() {
                                    session.set_build_symmetry(Some(MirrorPlane::Y(target.hit.y)));
                                }
                                if ui.button("Z").clicked() {
                                    session.set_build_symmetry(Some(MirrorPlane::Z(target.hit.z)));
                                }
                            }
                        });
                        if shape != current.brush.shape
                            || primary != current.brush.primary
                            || secondary != current.brush.secondary
                        {
                            session.set_build_brush(BuildBrush {
                                shape,
                                primary,
                                secondary,
                            });
                        }
                        ui.separator();
                        let selection = session.blueprint_selection();
                        let selection_value = selection
                            .map(|selection| {
                                format!(
                                    "{}x{}x{} ({}, {}, {}) -> ({}, {}, {})",
                                    selection.size[0],
                                    selection.size[1],
                                    selection.size[2],
                                    selection.start.x,
                                    selection.start.y,
                                    selection.start.z,
                                    selection.end.x,
                                    selection.end.y,
                                    selection.end.z
                                )
                            })
                            .unwrap_or_else(|| hud_strings.blueprint_none.clone());
                        ui.label(format!(
                            "{}: {}",
                            hud_strings.blueprint_selection, selection_value
                        ));
                        let active_blueprint = session.active_blueprint().cloned();
                        let active_value = active_blueprint
                            .as_ref()
                            .map(|blueprint| {
                                format!(
                                    "{}x{}x{} / {}",
                                    blueprint.size[0],
                                    blueprint.size[1],
                                    blueprint.size[2],
                                    blueprint.voxels.len()
                                )
                            })
                            .unwrap_or_else(|| hud_strings.blueprint_none.clone());
                        ui.label(format!(
                            "{}: {}",
                            hud_strings.blueprint_active, active_value
                        ));
                        let system_strings = &localizer.strings().system;
                        ui.horizontal(|ui| {
                            ui.label(&hud_strings.blueprint_name);
                            ui.add(
                                egui::TextEdit::singleline(session.blueprint_name_mut())
                                    .desired_width(144.0),
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            if let Some(target) = session.target() {
                                if ui.button(&hud_strings.blueprint_start).clicked() {
                                    session.start_blueprint_selection(target.hit);
                                }
                                if ui.button(&hud_strings.blueprint_end).clicked() {
                                    session.finish_blueprint_selection(target.hit);
                                }
                            }
                            if ui.button(&hud_strings.blueprint_clear).clicked() {
                                session.clear_blueprint_selection();
                            }
                        });
                        let blueprint_name = session.blueprint_name().trim().to_owned();
                        let can_capture = selection.is_some_and(|selection| selection.capturable);
                        if ui
                            .add_enabled(
                                can_capture,
                                egui::Button::new(&hud_strings.blueprint_capture),
                            )
                            .clicked()
                        {
                            let _ = session.capture_blueprint_selection();
                        }
                        ui.horizontal_wrapped(|ui| {
                            let has_blueprint = active_blueprint.is_some();
                            if ui
                                .add_enabled(
                                    has_blueprint && !blueprint_name.is_empty(),
                                    egui::Button::new(&hud_strings.blueprint_save),
                                )
                                .clicked()
                            {
                                let blueprint = active_blueprint
                                    .clone()
                                    .expect("save button requires an active blueprint");
                                match save::save_blueprint(&blueprint_name, &blueprint) {
                                    Ok(_) => {
                                        session.push_system_message(format!(
                                            "{} {}",
                                            system_strings.blueprint_saved, blueprint_name
                                        ));
                                    }
                                    Err(error) => {
                                        session.push_system_message(format!(
                                            "{} {}: {error}",
                                            system_strings.blueprint_save_failed, blueprint_name
                                        ));
                                    }
                                }
                            }
                            if ui
                                .add_enabled(
                                    !blueprint_name.is_empty(),
                                    egui::Button::new(&hud_strings.blueprint_load),
                                )
                                .clicked()
                            {
                                match save::load_blueprint(&blueprint_name) {
                                    Ok(blueprint) => {
                                        let voxel_count = blueprint.voxels.len();
                                        session.set_active_blueprint(blueprint);
                                        session.push_system_message(format!(
                                            "{} {} ({voxel_count} voxels)",
                                            system_strings.blueprint_loaded, blueprint_name
                                        ));
                                    }
                                    Err(error) => {
                                        session.push_system_message(format!(
                                            "{} {}: {error}",
                                            system_strings.blueprint_load_failed, blueprint_name
                                        ));
                                    }
                                }
                            }
                            if ui
                                .add_enabled(
                                    has_blueprint && !blueprint_name.is_empty(),
                                    egui::Button::new(&hud_strings.blueprint_export),
                                )
                                .clicked()
                            {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("Cosmos Blueprint", &["toml"])
                                    .set_file_name(&save::blueprint_file_name(&blueprint_name))
                                    .save_file()
                                {
                                    let blueprint = active_blueprint
                                        .clone()
                                        .expect("export button requires an active blueprint");
                                    match save::export_blueprint(&path, &blueprint_name, &blueprint)
                                    {
                                        Ok(exported_path) => {
                                            session.push_system_message(format!(
                                                "{} {}",
                                                system_strings.blueprint_exported,
                                                exported_path.display()
                                            ));
                                        }
                                        Err(error) => {
                                            session.push_system_message(format!(
                                                "{} {}: {error}",
                                                system_strings.blueprint_export_failed,
                                                blueprint_name
                                            ));
                                        }
                                    }
                                }
                            }
                            if ui.button(&hud_strings.blueprint_import).clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("Cosmos Blueprint", &["toml"])
                                    .pick_file()
                                {
                                    match save::import_blueprint(&path) {
                                        Ok(imported) => {
                                            *session.blueprint_name_mut() = imported.name;
                                            session.set_active_blueprint(imported.blueprint);
                                            session.push_system_message(format!(
                                                "{} {}",
                                                system_strings.blueprint_imported,
                                                path.display()
                                            ));
                                        }
                                        Err(error) => {
                                            session.push_system_message(format!(
                                                "{} {}: {error}",
                                                system_strings.blueprint_import_failed,
                                                path.display()
                                            ));
                                        }
                                    }
                                }
                            }
                            if ui
                                .add_enabled(
                                    has_blueprint,
                                    egui::Button::new(&hud_strings.blueprint_stamp),
                                )
                                .clicked()
                            {
                                if session.stamp_active_blueprint() {
                                    session.push_system_message(&system_strings.blueprint_stamped);
                                } else {
                                    session.push_system_message(
                                        &system_strings.blueprint_stamp_failed,
                                    );
                                }
                            }
                        });
                    });
                });

            egui::Area::new("chat_area".into())
                .anchor(Align2::LEFT_BOTTOM, [16.0, -100.0])
                .show(ctx, |ui| {
                    egui::Frame::window(ui.style()).show(ui, |ui| {
                        ui.set_min_width(360.0);
                        let history = session.chat().history();
                        let start = history.len().saturating_sub(if session.chat().is_open() {
                            10
                        } else {
                            4
                        });
                        let mut chat_action = None;
                        for entry in &history[start..] {
                            let color = chat_color(&entry.kind);
                            let sender = entry.sender.clone();
                            let player_entry = matches!(
                                entry.kind,
                                ChatMessageKind::Player | ChatMessageKind::Whisper { .. }
                            );
                            let sender_muted = player_entry && session.chat().is_muted(&sender);
                            ui.horizontal_wrapped(|ui| {
                                if player_entry {
                                    draw_player_chat_action_label(
                                        ui,
                                        &format!("{sender}:"),
                                        &sender,
                                        color,
                                        sender_muted,
                                        true,
                                        &hud,
                                        &mut chat_action,
                                    );
                                } else {
                                    ui.colored_label(color, format!("{}:", entry.sender));
                                }
                                ui.colored_label(color, &entry.content);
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
                        if session.chat().is_open() {
                            ui.separator();
                            let response = ui.add(
                                egui::TextEdit::singleline(session.chat_mut().draft_mut())
                                    .hint_text("")
                                    .desired_width(320.0),
                            );
                            response.request_focus();
                            if response.lost_focus()
                                && ctx.input(|i| i.key_pressed(egui::Key::Enter))
                            {
                                let _ = session.submit_chat("player-local");
                            }
                        }
                    });
                });

            egui::SidePanel::right("achievement_panel")
                .exact_width(220.0)
                .show(ctx, |ui| {
                    if !hud.player_roster.players.is_empty() {
                        ui.heading(&hud.player_roster.title);
                        ui.separator();
                        egui::ScrollArea::vertical()
                            .max_height(140.0)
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
                                            &hud,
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
                                            let _ = session
                                                .chat_mut()
                                                .toggle_mute_with_feedback(&player);
                                        }
                                    }
                                }
                            });
                        ui.add_space(8.0);
                    }

                    ui.heading(&hud.achievement_title);
                    ui.separator();
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        for entry in &achievements.entries {
                            let indent = "  ".repeat(entry.depth);
                            let prefix = if entry.unlocked { "[x]" } else { "[ ]" };
                            ui.small(format!(
                                "{}{} {} {}/{}",
                                indent, prefix, entry.name, entry.progress, entry.target
                            ));
                            if entry.revealed {
                                ui.small(format!("{}{}", indent, entry.description));
                            }
                            ui.add_space(4.0);
                        }
                    });
                });

            egui::Area::new("toast_area".into())
                .anchor(Align2::RIGHT_TOP, [-196.0, 16.0])
                .show(ctx, |ui| {
                    for toast in visible_toasts {
                        egui::Frame::window(ui.style()).show(ui, |ui| {
                            ui.set_min_width(220.0);
                            ui.label(RichText::new(&toast.title).strong());
                            ui.small(&toast.description);
                        });
                        ui.add_space(8.0);
                    }
                });

            if let Some(debug_overlay) = debug_overlay {
                egui::Area::new("debug_overlay".into())
                    .anchor(Align2::LEFT_TOP, [16.0, 16.0])
                    .show(ctx, |ui| {
                        egui::Frame::window(ui.style()).show(ui, |ui| {
                            ui.set_min_width(320.0);
                            ui.label(RichText::new(&debug_overlay.title).strong());
                            for line in &debug_overlay.lines {
                                ui.small(line);
                            }
                        });
                    });
            }

            if let Some(machine_panel) = machine_panel {
                draw_machine_panel(ctx, session, &machine_panel);
            }

            if let Some(editor) = session.script_editor().cloned() {
                let mut selected_language = editor.language;
                let script_strings = &localizer.strings().script_editor;
                egui::Window::new(format!("{} {:?}", script_strings.title, editor.pos))
                    .default_width(520.0)
                    .default_height(420.0)
                    .show(ctx, |ui| {
                        let powered = session
                            .script_editor_powered()
                            .expect("processor editor window requires live power state");
                        ui.label(format!(
                            "{}: {} | {}: {} | {}: {} | {}: {} | {}: {} | {}: {} KB",
                            script_strings.runtime,
                            editor.language.as_str(),
                            script_strings.chip,
                            editor.chip.as_str(),
                            script_strings.power,
                            if powered {
                                &script_strings.on
                            } else {
                                &script_strings.off
                            },
                            script_strings.running,
                            editor.running,
                            script_strings.fuel_per_tick,
                            editor.chip.quota().fuel_per_tick,
                            script_strings.memory,
                            editor.chip.quota().max_memory_bytes / 1024,
                        ));
                        ui.horizontal(|ui| {
                            ui.label(&script_strings.target);
                            ui.radio_value(
                                &mut selected_language,
                                ScriptLanguage::Python,
                                &script_strings.python,
                            );
                            ui.radio_value(
                                &mut selected_language,
                                ScriptLanguage::Wasm,
                                &script_strings.wasm,
                            );
                        });
                        match selected_language {
                            ScriptLanguage::Python => {
                                ui.small(&script_strings.python_help);
                            }
                            ScriptLanguage::Wasm => {
                                ui.small(&script_strings.wasm_help);
                            }
                        }
                        ui.horizontal(|ui| {
                            if ui.button(&script_strings.save).clicked() {
                                let _ = session.save_script_editor();
                            }
                            if ui.button(&script_strings.run).clicked() {
                                let _ = session.start_script_editor();
                            }
                            if ui.button(&script_strings.stop).clicked() {
                                let _ = session.stop_script_editor();
                            }
                            if ui.button(&script_strings.reset).clicked() {
                                let _ = session.reset_script_editor();
                            }
                            if ui.button(&script_strings.close).clicked() {
                                session.close_script_editor();
                            }
                        });
                        ui.separator();
                        if let Some(active) = session.script_editor_mut() {
                            let mut layouter =
                                |ui: &egui::Ui, text: &dyn egui::TextBuffer, wrap_width: f32| {
                                    let mut job =
                                        highlight_script_source(selected_language, text.as_str());
                                    job.wrap.max_width = wrap_width;
                                    ui.fonts_mut(|fonts| fonts.layout_job(job))
                                };
                            ui.add(
                                egui::TextEdit::multiline(&mut active.editor_buffer)
                                    .font(egui::TextStyle::Monospace)
                                    .layouter(&mut layouter)
                                    .desired_rows(14)
                                    .desired_width(f32::INFINITY),
                            );
                            ui.separator();
                            ui.label(&script_strings.terminal);
                            egui::ScrollArea::vertical()
                                .max_height(160.0)
                                .show(ui, |ui| {
                                    for entry in &active.terminal {
                                        let color = match entry.kind {
                                            ScriptMessageKind::Info => Color32::LIGHT_GREEN,
                                            ScriptMessageKind::CompileError => Color32::LIGHT_RED,
                                            ScriptMessageKind::ValidationError => Color32::YELLOW,
                                            ScriptMessageKind::RuntimeError => Color32::RED,
                                        };
                                        ui.colored_label(color, &entry.text);
                                    }
                                });
                        }
                    });
                if selected_language != editor.language {
                    session.set_script_editor_language(selected_language);
                }
            }

            if open_host {
                app.host_current_session();
                return;
            }

            if let Some(phase) = in_game_remote_loading_phase {
                let overlay_state = LoadingState::with_total(phase, 1);
                let model = LoadingViewModel::from_state(&overlay_state, &localizer);
                egui::Area::new("in_game_remote_loading".into())
                    .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
                    .show(ctx, |ui| {
                        egui::Frame::window(ui.style()).show(ui, |ui| {
                            ui.set_min_width(320.0);
                            ui.vertical_centered(|ui| {
                                ui.heading(model.title);
                                ui.label(model.label);
                                ui.label(model.progress_text);
                                ui.add(
                                    egui::ProgressBar::new(model.progress_fraction)
                                        .text(model.spinner.to_string())
                                        .desired_width(260.0),
                                );
                            });
                        });
                    });
            }

            if frame_index % 600 == 0 {
                ctx.request_repaint();
            }
        }
        AppScreen::StartMenu(_) => unreachable!("start menu handled before UI match"),
        AppScreen::Settings(_) => unreachable!("settings screen handled before UI match"),
        AppScreen::Exiting => {}
    }
}

fn draw_start_menu_ui(
    ctx: &egui::Context,
    app: &mut CosmosApp,
    localizer: &crate::i18n::Localizer,
    save_thumbnail: Option<&TextureHandle>,
) {
    let mut activate = None;
    let mut load_selected = false;
    let mut export_selected = false;
    let mut import_save = false;
    let mut rename_selected = false;
    let mut delete_selected = false;

    {
        let menu = match &mut app.screen {
            AppScreen::StartMenu(menu) => menu,
            AppScreen::Loading(_)
            | AppScreen::RemoteLoading(_)
            | AppScreen::InGame(_)
            | AppScreen::Settings(_)
            | AppScreen::Exiting => panic!("start menu UI rendered outside start menu screen"),
        };
        let model = StartMenuViewModel::from_state(menu, localizer);
        let mut selected_mode = model.selected_mode;

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(48.0);
                ui.heading(&model.title);
                ui.add_space(16.0);
                ui.label(format!(
                    "{}: {}",
                    model.game_mode_label, model.selected_mode_label
                ));
                ui.horizontal(|ui| {
                    for mode in GameMode::ALL {
                        if ui
                            .radio_value(
                                &mut selected_mode,
                                mode,
                                mode.label(&localizer.strings().game_mode),
                            )
                            .clicked()
                        {
                            menu.select_mode(mode);
                        }
                    }
                });
                if let Some(continue_hint) = &model.continue_hint {
                    ui.small(continue_hint);
                }
                ui.add_space(12.0);
                for StartMenuItemViewModel {
                    action,
                    label,
                    enabled,
                } in &model.items
                {
                    let response = ui.add_enabled(
                        *enabled,
                        egui::Button::new(label).selected(*action == model.selected),
                    );
                    if response.clicked() {
                        activate = Some(*action);
                    }
                }

                match model.selected {
                    crate::menu::StartMenuAction::HostGame => {
                        ui.add_space(16.0);
                        ui.separator();
                        ui.add_space(12.0);
                        ui.label(&model.player_name_label);
                        ui.text_edit_singleline(menu.player_name_buffer_mut());
                        ui.label(&model.host_port_label);
                        ui.text_edit_singleline(menu.host_port_buffer_mut());
                        if ui.button(&model.start_host_label).clicked() {
                            activate = Some(crate::menu::StartMenuAction::HostGame);
                        }
                    }
                    crate::menu::StartMenuAction::JoinServer => {
                        ui.add_space(16.0);
                        ui.separator();
                        ui.add_space(12.0);
                        ui.label(&model.player_name_label);
                        ui.text_edit_singleline(menu.player_name_buffer_mut());
                        ui.label(&model.server_address_label);
                        ui.text_edit_singleline(menu.server_addr_buffer_mut());
                        if ui.button(&model.connect_server_label).clicked() {
                            activate = Some(crate::menu::StartMenuAction::JoinServer);
                        }
                    }
                    _ => {}
                }

                if let Some(network_error) = &model.network_error {
                    ui.add_space(12.0);
                    ui.colored_label(
                        Color32::from_rgb(255, 120, 120),
                        format!("{}: {}", model.network_error_label, network_error),
                    );
                }

                if model.save_browser_open {
                    ui.add_space(24.0);
                    ui.separator();
                    ui.add_space(12.0);
                    ui.heading(&model.saves_title);
                    if model.save_slots.is_empty() {
                        ui.small(&model.no_saves_label);
                        ui.add_space(8.0);
                        if ui.button(&model.import_save_label).clicked() {
                            import_save = true;
                        }
                    } else {
                        ui.columns(2, |columns| {
                            columns[0].vertical(|ui| {
                                for slot in &model.save_slots {
                                    if ui.selectable_label(slot.selected, &slot.name).clicked() {
                                        menu.select_save(slot.index);
                                    }
                                }
                            });
                            columns[1].vertical(|ui| {
                                let selected = model
                                    .selected_save
                                    .and_then(|index| {
                                        model.save_slots.iter().find(|slot| slot.index == index)
                                    })
                                    .unwrap_or_else(|| {
                                        panic!(
                                            "save browser open without a selected save view model"
                                        )
                                    });
                                ui.label(format!("{}: {}", model.save_name_label, selected.name));
                                ui.label(format!(
                                    "{}: {}",
                                    model.game_mode_label, selected.game_mode_label
                                ));
                                ui.label(format!(
                                    "{}: {}",
                                    model.last_played_label, selected.last_played
                                ));
                                ui.label(format!(
                                    "{}: {}",
                                    model.play_time_label, selected.play_time
                                ));
                                if let Some(save_thumbnail) = save_thumbnail {
                                    ui.add(
                                        egui::Image::new(save_thumbnail)
                                            .fit_to_exact_size(egui::vec2(256.0, 144.0)),
                                    );
                                } else {
                                    ui.small(&model.thumbnail_unavailable_label);
                                }
                                ui.add_space(8.0);
                                ui.text_edit_singleline(menu.rename_buffer_mut());
                                ui.horizontal(|ui| {
                                    if ui.button(&model.load_save_label).clicked() {
                                        load_selected = true;
                                    }
                                    if ui.button(&model.export_save_label).clicked() {
                                        export_selected = true;
                                    }
                                    if ui.button(&model.import_save_label).clicked() {
                                        import_save = true;
                                    }
                                    if ui.button(&model.rename_save_label).clicked() {
                                        rename_selected = true;
                                    }
                                    if ui.button(&model.delete_save_label).clicked() {
                                        delete_selected = true;
                                    }
                                });
                            });
                        });
                    }
                }
            });
        });
        if selected_mode != model.selected_mode {
            menu.select_mode(selected_mode);
        }
        if let Some(action) = activate {
            menu.select(action);
        }
    }

    if rename_selected {
        app.rename_selected_save();
    }
    if delete_selected {
        app.delete_selected_save();
    }
    if export_selected {
        app.export_selected_save();
    }
    if import_save {
        app.import_save_archive();
    }
    if load_selected {
        app.load_selected_save();
    } else if activate.is_some() {
        app.activate_menu_selection();
    }
}

fn draw_settings_ui(ctx: &egui::Context, app: &mut CosmosApp, localizer: &crate::i18n::Localizer) {
    let settings = &localizer.strings().settings;
    let mut draft = app.settings.clone();
    let mut go_back = false;
    let (mut awaiting_binding, mut friend_code_buffer, mut friend_status) = match &app.screen {
        AppScreen::Settings(state) => (
            state.awaiting_binding,
            state.friend_code_buffer.clone(),
            state.friend_status.clone(),
        ),
        AppScreen::StartMenu(_)
        | AppScreen::Loading(_)
        | AppScreen::RemoteLoading(_)
        | AppScreen::InGame(_)
        | AppScreen::Exiting => panic!("settings UI rendered outside settings screen"),
    };
    let mut add_friend = false;
    let mut remove_friend = false;
    let mut remove_friend_code = None;

    egui::CentralPanel::default().show(ctx, |ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(60.0);
            ui.heading(&settings.title);
            ui.add_space(12.0);
            ui.label(&settings.language);
            for language in Language::all() {
                ui.radio_value(
                    &mut draft.language,
                    language,
                    app.localizer.language_label(language),
                );
            }
            ui.add_space(12.0);
            ui.heading(&settings.identity);
            ui.monospace(format!(
                "{}: {}",
                settings.identity_code,
                app.identity_code_text()
            ));
            ui.heading(&settings.friends);
            ui.label(format!("{}: {}", settings.friend_count, app.friend_count()));
            ui.horizontal(|ui| {
                ui.label(&settings.friend_code);
                ui.add(egui::TextEdit::singleline(&mut friend_code_buffer).desired_width(300.0));
            });
            ui.horizontal(|ui| {
                if ui.button(&settings.add_friend).clicked() {
                    add_friend = true;
                }
                if ui.button(&settings.remove_friend).clicked() {
                    remove_friend = true;
                }
            });
            let friend_codes = app.friend_code_texts();
            if !friend_codes.is_empty() {
                egui::ScrollArea::vertical()
                    .max_height(120.0)
                    .show(ui, |ui| {
                        for code in &friend_codes {
                            ui.horizontal(|ui| {
                                ui.monospace(code);
                                if ui.small_button(&settings.remove_friend).clicked() {
                                    remove_friend_code = Some(code.clone());
                                }
                            });
                        }
                    });
            }
            if let Some(status) = &friend_status {
                ui.small(status);
            }
            ui.add_space(12.0);
            ui.label(&settings.quality);
            for quality in GraphicsQuality::all() {
                let label = match quality {
                    GraphicsQuality::Standard => &settings.quality_standard,
                    GraphicsQuality::High => &settings.quality_high,
                };
                ui.radio_value(&mut draft.graphics_quality, quality, label);
            }
            let mut render_scale = draft.render_scale.get();
            if ui
                .add(
                    egui::Slider::new(&mut render_scale, RenderScale::MIN..=RenderScale::MAX)
                        .text(&settings.render_scale)
                        .fixed_decimals(2),
                )
                .changed()
            {
                draft.render_scale = RenderScale::new(render_scale);
            }
            ui.checkbox(&mut draft.vsync_enabled, &settings.vsync);
            let mut uncapped = draft.fps_cap.is_none();
            ui.checkbox(&mut uncapped, &settings.uncapped);
            let mut fps_cap = draft.fps_cap.unwrap_or(60);
            let changed = ui
                .add_enabled(
                    !uncapped,
                    egui::Slider::new(&mut fps_cap, 30..=240)
                        .text(&settings.fps_cap)
                        .suffix(" FPS"),
                )
                .changed();
            if uncapped {
                draft.fps_cap = None;
            } else if changed || draft.fps_cap.is_none() {
                draft.fps_cap = Some(fps_cap);
            }
            ui.add_space(12.0);
            ui.heading(&settings.audio);
            ui.add(
                egui::Slider::new(&mut draft.audio.master, 0.0..=1.0).text(&settings.master_volume),
            );
            ui.add(
                egui::Slider::new(&mut draft.audio.music, 0.0..=1.0).text(&settings.music_volume),
            );
            ui.add(
                egui::Slider::new(&mut draft.audio.effects, 0.0..=1.0)
                    .text(&settings.effects_volume),
            );
            ui.add(
                egui::Slider::new(&mut draft.audio.voice, 0.0..=1.0).text(&settings.voice_volume),
            );
            ui.add(
                egui::Slider::new(&mut draft.audio.ambient, 0.0..=1.0)
                    .text(&settings.ambient_volume),
            );
            ui.add_space(12.0);
            ui.heading(&settings.controls);
            ui.add(
                egui::Slider::new(&mut draft.look.mouse_sensitivity, 0.1..=4.0)
                    .text(&settings.mouse_sensitivity),
            );
            ui.checkbox(&mut draft.look.invert_y, &settings.invert_y);
            ui.add_space(8.0);
            for action in BindingAction::all() {
                let action_label = match action {
                    BindingAction::MoveForward => &settings.move_forward,
                    BindingAction::MoveBackward => &settings.move_backward,
                    BindingAction::MoveLeft => &settings.move_left,
                    BindingAction::MoveRight => &settings.move_right,
                    BindingAction::OpenChat => &settings.open_chat,
                    BindingAction::ToggleScriptEditor => &settings.toggle_script_editor,
                };
                ui.horizontal(|ui| {
                    ui.label(action_label);
                    let button_label = if awaiting_binding == Some(PendingBinding::Keyboard(action))
                    {
                        settings.press_key.clone()
                    } else {
                        app.settings.controls.binding(action).label()
                    };
                    if ui.button(button_label).clicked() {
                        awaiting_binding = Some(PendingBinding::Keyboard(action));
                    }
                });
            }
            ui.add_space(12.0);
            ui.heading(&settings.gamepad);
            for action in GamepadBindingAction::all() {
                let action_label = match action {
                    GamepadBindingAction::OpenChat => &settings.open_chat,
                    GamepadBindingAction::ToggleScriptEditor => &settings.toggle_script_editor,
                    GamepadBindingAction::InteractTarget => &settings.interact_target,
                    GamepadBindingAction::BreakTarget => &settings.break_target,
                    GamepadBindingAction::QuickbarPrevious => &settings.quickbar_previous,
                    GamepadBindingAction::QuickbarNext => &settings.quickbar_next,
                };
                ui.horizontal(|ui| {
                    ui.label(action_label);
                    let button_label = if awaiting_binding == Some(PendingBinding::Gamepad(action))
                    {
                        settings.press_button.clone()
                    } else {
                        app.settings.gamepad.binding(action).label().to_owned()
                    };
                    if ui.button(button_label).clicked() {
                        awaiting_binding = Some(PendingBinding::Gamepad(action));
                    }
                });
            }
            ui.add_space(12.0);
            ui.heading(&settings.gameplay);
            ui.checkbox(&mut draft.gameplay.hints_enabled, &settings.hints_enabled);
            ui.checkbox(
                &mut draft.gameplay.coordinates_visible,
                &settings.coordinates_visible,
            );
            ui.add(
                egui::Slider::new(
                    &mut draft.gameplay.camera_fov_degrees,
                    MIN_CAMERA_FOV_DEGREES..=MAX_CAMERA_FOV_DEGREES,
                )
                .text(&settings.camera_fov)
                .suffix("°")
                .fixed_decimals(0),
            );
            ui.label(&settings.crosshair_style);
            for style in CrosshairStyle::all() {
                let label = match style {
                    CrosshairStyle::Plus => &settings.crosshair_plus,
                    CrosshairStyle::Dot => &settings.crosshair_dot,
                    CrosshairStyle::Ring => &settings.crosshair_ring,
                };
                ui.radio_value(&mut draft.gameplay.crosshair_style, style, label);
            }
            ui.add_space(12.0);
            ui.heading(&settings.accessibility);
            ui.add(
                egui::Slider::new(&mut draft.accessibility.ui_scale, 0.75..=1.75)
                    .text(&settings.ui_scale),
            );
            ui.add_space(12.0);
            if ui.button(&settings.back).clicked() {
                go_back = true;
            }
        });
    });

    if draft != app.settings {
        app.apply_settings(draft);
    }
    if add_friend || remove_friend || remove_friend_code.is_some() {
        let result = if add_friend {
            app.add_friend_code(&friend_code_buffer)
        } else {
            app.remove_friend_code(
                remove_friend_code
                    .as_deref()
                    .unwrap_or(friend_code_buffer.as_str()),
            )
        };
        friend_status = Some(match result {
            Ok(()) if add_friend => settings.friend_added.clone(),
            Ok(()) => settings.friend_removed.clone(),
            Err(error) if error == "friend-already-added" => settings.friend_already_added.clone(),
            Err(error) if error == "friend-missing" => settings.friend_missing.clone(),
            Err(_) => settings.friend_invalid.clone(),
        });
    }
    if let AppScreen::Settings(state) = &mut app.screen {
        state.awaiting_binding = awaiting_binding;
        state.friend_code_buffer = friend_code_buffer;
        state.friend_status = friend_status;
    }
    if go_back {
        app.return_to_start_menu();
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
    use std::time::Duration;

    use egui::Color32;

    use super::{
        ScriptHighlightKind, fps_cap_interval, highlight_script_source, script_editor_text_format,
    };
    use cosmos_core::script::ScriptLanguage;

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

    #[test]
    fn python_editor_highlighting_marks_keywords_strings_and_comments() {
        let job = highlight_script_source(
            ScriptLanguage::Python,
            "def tick():\n    return \"chip\" 42 # powered\n",
        );

        assert_eq!(
            section_color(&job, "def"),
            Some(script_editor_text_format(ScriptHighlightKind::Keyword).color)
        );
        assert_eq!(
            section_color(&job, "\"chip\""),
            Some(script_editor_text_format(ScriptHighlightKind::String).color)
        );
        assert_eq!(
            section_color(&job, "42"),
            Some(script_editor_text_format(ScriptHighlightKind::Number).color)
        );
        assert_eq!(
            section_color(&job, "# powered"),
            Some(script_editor_text_format(ScriptHighlightKind::Comment).color)
        );
    }

    #[test]
    fn wasm_editor_highlighting_marks_keywords_and_symbols() {
        let job = highlight_script_source(
            ScriptLanguage::Wasm,
            "(component (func $tick (result i32) i32.const 7) ;; diagnostics\n)",
        );

        assert_eq!(
            section_color(&job, "component"),
            Some(script_editor_text_format(ScriptHighlightKind::Keyword).color)
        );
        assert_eq!(
            section_color(&job, "$tick"),
            Some(script_editor_text_format(ScriptHighlightKind::Symbol).color)
        );
        assert_eq!(
            section_color(&job, "7"),
            Some(script_editor_text_format(ScriptHighlightKind::Number).color)
        );
        assert_eq!(
            section_color(&job, ";; diagnostics"),
            Some(script_editor_text_format(ScriptHighlightKind::Comment).color)
        );
    }

    fn section_color(job: &egui::text::LayoutJob, text: &str) -> Option<Color32> {
        job.sections.iter().find_map(|section| {
            let span = &job.text[section.byte_range.clone()];
            (span == text).then_some(section.format.color)
        })
    }
}
