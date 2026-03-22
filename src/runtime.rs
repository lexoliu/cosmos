use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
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
        }
    }

    pub fn run(self) -> Result<(), winit::error::EventLoopError> {
        let event_loop = EventLoop::new()?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let mut runtime = self;
        event_loop.run_app(&mut runtime)
    }
}

impl ApplicationHandler for ClientRuntime {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        // Phase 0/1 startup chooses English by default; Japanese bundle is loaded here so both launch languages stay verified.
        self.app.set_language(Language::English);
        let _ = crate::i18n::Localizer::load(Language::Japanese).strings().menu.title.as_str();

        let attrs = WindowAttributes::default().with_title(self.app.localizer.strings().menu.title.clone());
        let window = event_loop
            .create_window(attrs)
            .expect("failed to create window");
        let window_id = window.id();

        if let AppScreen::StartMenu(menu) = &mut self.app.screen {
            menu.move_next();
            menu.move_prev();
            let _ = menu.selected();
            self.app.activate_menu_selection();
        }

        if let Some(spawn) = self.app.spawn_point() {
            self.camera = Some(CameraState::from_spawn(spawn));
        }

        if let AppScreen::InGame { world, .. } = &self.app.screen {
            self.render_bridge.sync_world(world.voxels());
        }

        let (gpu, window) = self
            .runtime
            .block_on(GpuContext::new(window))
            .expect("failed to initialize gpu context");

        self.window_id = Some(window_id);
        self.gpu = Some(gpu);
        self.window = Some(window);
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
            WindowEvent::RedrawRequested => {
                let preset = match &self.app.screen {
                    AppScreen::InGame { .. }
                        if self.render_bridge.uploaded_chunk_count() > 0
                            && self.render_bridge.uploaded_word_count() > 0 => 1,
                    _ => self.app.render_preset(),
                };
                if let Some(gpu) = &mut self.gpu {
                    gpu.presenter
                        .upload_scene_words(&gpu.device, &gpu.queue, self.render_bridge.payload_words());
                    gpu.present_compute(preset);
                }

                match &self.app.screen {
                    AppScreen::StartMenu(menu) => {
                        let strings = &self.app.localizer.strings().menu;
                        let _ = (
                            menu.selected(),
                            strings.title.as_str(),
                            crate::menu::StartMenuState::ITEMS[0].label(strings),
                            crate::menu::StartMenuState::ITEMS[1].label(strings),
                            crate::menu::StartMenuState::ITEMS[2].label(strings),
                            crate::menu::StartMenuState::ITEMS[3].label(strings),
                            self.app.localizer.language(),
                        );
                    }
                    AppScreen::Loading(state) => {
                        let loading = self.app.localizer.strings().menu.loading.as_str();
                        let _ = (state.spinner(), state.phase(), state.label(loading));
                    }
                    AppScreen::InGame { world, active_planet } => {
                        let _ = (
                            world.len(),
                            world.active_chunks().len(cosmos_simulate::SimKind::Thermal),
                            active_planet.radius,
                            self.camera.map(|c| c.position),
                        );
                    }
                    AppScreen::Settings | AppScreen::Exiting => {}
                }

                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}
