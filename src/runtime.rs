use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::app::{AppScreen, CosmosApp};
use cosmos_render::GpuContext;

pub struct ClientRuntime {
    app: CosmosApp,
    runtime: tokio::runtime::Runtime,
    window: Option<Window>,
    window_id: Option<WindowId>,
    gpu: Option<GpuContext>,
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

        let attrs = WindowAttributes::default().with_title("Cosmos");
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
                if let Some(gpu) = &mut self.gpu {
                    gpu.render_clear(wgpu::Color {
                        r: 0.02,
                        g: 0.02,
                        b: 0.03,
                        a: 1.0,
                    });
                }

                match &self.app.screen {
                    AppScreen::StartMenu(menu) => {
                        let _ = menu.selected();
                    }
                    AppScreen::InGame { world } => {
                        let _ = world.len();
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
