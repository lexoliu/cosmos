use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::app::{AppScreen, CosmosApp};
use crate::camera::CameraState;
use crate::i18n::Language;
use crate::render_bridge::RenderBridge;
use cosmos_render::GpuContext;

pub struct ClientRuntime {
    app: CosmosApp,
    runtime: tokio::runtime::Runtime,
    window: Option<Window>,
    window_id: Option<WindowId>,
    gpu: Option<GpuContext>,
    render_bridge: RenderBridge,
    camera: Option<CameraState>,
    frame_index: u32,
    scene_uploaded: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputAction {
    None,
    MenuNext,
    MenuPrev,
    Activate,
    CycleLanguage,
    SetLanguage(Language),
    OpenChat,
    SelectQuickbar(usize),
    ReturnToMenu,
    Exit,
}

impl ClientRuntime {
    pub fn new(app: CosmosApp) -> Self {
        let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
        Self {
            app,
            runtime,
            window: None,
            window_id: None,
            gpu: None,
            render_bridge: RenderBridge::new(),
            camera: None,
            frame_index: 0,
            scene_uploaded: false,
        }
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
                    "{} — {} — {}",
                    strings.title,
                    menu.selected().label(strings),
                    language_label
                )
            }
            AppScreen::Loading(session) => {
                let strings = &self.app.localizer.strings().loading;
                let state = session.state();
                format!(
                    "{} — {} {}/{}",
                    strings.title,
                    state.label(&strings.generate_world),
                    state.completed_steps(),
                    state.total_steps()
                )
            }
            AppScreen::InGame(session) => {
                format!(
                    "{} — {}",
                    self.app.localizer.strings().menu.title,
                    session.active_planet().name
                )
            }
            AppScreen::Settings => {
                let strings = &self.app.localizer.strings().settings;
                format!("{} — {}", strings.title, self.current_language_label())
            }
            AppScreen::Exiting => self.app.localizer.strings().menu.title.clone(),
        };
        window.set_title(&title);
    }

    fn current_language_label(&self) -> &str {
        let settings = &self.app.localizer.strings().settings;
        match self.app.localizer.language() {
            Language::English => &settings.english,
            Language::Japanese => &settings.japanese,
        }
    }

    fn reset_scene_upload(&mut self) {
        self.render_bridge = RenderBridge::new();
        self.camera = None;
        self.scene_uploaded = false;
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
            self.camera = Some(CameraState::from_spawn(
                session
                    .active_planet()
                    .spawn_point
                    .expect("active planet must have spawn point once in game"),
            ));
            self.scene_uploaded = true;
        }
    }

    fn handle_pressed_key(&mut self, event_loop: &ActiveEventLoop, key: &Key) {
        let action = match &self.app.screen {
            AppScreen::StartMenu(_) => match key {
                Key::Named(NamedKey::ArrowDown) => InputAction::MenuNext,
                Key::Named(NamedKey::ArrowUp) => InputAction::MenuPrev,
                Key::Named(NamedKey::Enter) => InputAction::Activate,
                Key::Named(NamedKey::Tab) => InputAction::CycleLanguage,
                Key::Named(NamedKey::Escape) => InputAction::Exit,
                _ => InputAction::None,
            },
            AppScreen::Loading(_) => InputAction::None,
            AppScreen::InGame(session) => match key {
                Key::Named(NamedKey::Escape) if session.chat().is_open() => InputAction::Activate,
                Key::Named(NamedKey::Escape) => InputAction::ReturnToMenu,
                Key::Character(text) if (text == "t" || text == "T") && !session.chat().is_open() => {
                    InputAction::OpenChat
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
            AppScreen::Settings => match key {
                Key::Named(NamedKey::ArrowLeft) | Key::Named(NamedKey::ArrowUp) => {
                    InputAction::SetLanguage(Language::English)
                }
                Key::Named(NamedKey::ArrowRight) | Key::Named(NamedKey::ArrowDown) => {
                    InputAction::SetLanguage(Language::Japanese)
                }
                Key::Named(NamedKey::Tab) => InputAction::CycleLanguage,
                Key::Named(NamedKey::Enter) | Key::Named(NamedKey::Escape) => {
                    InputAction::ReturnToMenu
                }
                _ => InputAction::None,
            },
            AppScreen::Exiting => InputAction::Exit,
        };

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
            InputAction::Activate => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.close_chat();
                } else {
                    self.app.activate_menu_selection();
                    self.reset_scene_upload();
                }
            }
            InputAction::CycleLanguage => {
                self.app.cycle_language();
            }
            InputAction::SetLanguage(language) => {
                self.app.set_language(language);
            }
            InputAction::OpenChat => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.open_chat();
                }
            }
            InputAction::SelectQuickbar(slot) => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    session.select_slot(slot);
                }
            }
            InputAction::ReturnToMenu => {
                self.app.return_to_start_menu();
                self.reset_scene_upload();
            }
            InputAction::Exit => {
                self.app.screen = AppScreen::Exiting;
                event_loop.exit();
            }
        }
        self.update_window_title();
    }

    fn shell_metrics(&self) -> (u32, u32) {
        match &self.app.screen {
            AppScreen::StartMenu(menu) => (menu.selected() as u32, 4),
            AppScreen::Loading(session) => {
                let state = session.state();
                (state.completed_steps() as u32, state.total_steps() as u32)
            }
            AppScreen::Settings => {
                let selected = match self.app.localizer.language() {
                    Language::English => 0,
                    Language::Japanese => 1,
                };
                (selected, 2)
            }
            AppScreen::InGame(_) | AppScreen::Exiting => (0, 1),
        }
    }

    fn render_frame(&mut self, event_loop: &ActiveEventLoop) {
        self.frame_index = self.frame_index.wrapping_add(1);

        if matches!(self.app.screen, AppScreen::Loading(_)) {
            let _ = self.app.render_preset();
            self.sync_ingame_state();
            self.update_window_title();
        }

        let preset = match &mut self.app.screen {
            AppScreen::StartMenu(_) => 3,
            AppScreen::Loading(_) => 4,
            AppScreen::InGame(_)
                if self.render_bridge.uploaded_chunk_count() > 0
                    && self.render_bridge.uploaded_word_count() > 0 =>
            {
                1
            }
            AppScreen::InGame(_) => 0,
            AppScreen::Settings => 5,
            AppScreen::Exiting => {
                event_loop.exit();
                0
            }
        };

        let (value, value_max) = self.shell_metrics();
        let scene_words = if matches!(self.app.screen, AppScreen::InGame(_)) {
            self.render_bridge.payload_words()
        } else {
            &[]
        };

        if let Some(gpu) = &mut self.gpu {
            gpu.presenter
                .set_overlay_state(self.frame_index, value, value_max);
            gpu.presenter
                .upload_scene_words(&gpu.device, &gpu.queue, scene_words);
            let probe = gpu.present_compute(preset);
            if let AppScreen::InGame(session) = &mut self.app.screen {
                session.apply_probe(self.render_bridge.decode_probe(probe));
            }
        }
    }
}

impl ApplicationHandler for ClientRuntime {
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

        let (gpu, window) = self
            .runtime
            .block_on(GpuContext::new(window))
            .expect("failed to initialize gpu context");

        self.window_id = Some(window_id);
        self.gpu = Some(gpu);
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

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let AppScreen::InGame(session) = &mut self.app.screen {
                    if session.chat().is_open() {
                        match &event.logical_key {
                            Key::Named(NamedKey::Backspace) if event.state == ElementState::Pressed => {
                                session.chat_mut().backspace();
                                return;
                            }
                            Key::Named(NamedKey::Enter) if event.state == ElementState::Pressed => {
                                let _ = session.submit_chat("player-local");
                                return;
                            }
                            Key::Character(text) if event.state == ElementState::Pressed => {
                                session.chat_mut().push_text(text);
                                return;
                            }
                            _ => {}
                        }
                    }
                }
                if event.state == ElementState::Pressed {
                    self.handle_pressed_key(event_loop, &event.logical_key);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button,
                ..
            } => {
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
                            let _ = session.place_selected();
                            self.render_bridge.sync_world(session.world().voxels());
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame(event_loop);
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}
