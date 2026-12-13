//! Swapchain frame acquisition and clear pass helpers.

use crate::GpuContext;

impl GpuContext {
    /// Acquire the next swapchain surface texture, reconfiguring on outdated or
    /// lost surfaces and returning `None` if this frame should be skipped.
    ///
    /// # Panics
    ///
    /// Panics if the surface reports `wgpu::SurfaceError::OutOfMemory`.
    #[must_use]
    pub fn acquire_surface_frame(&mut self) -> Option<wgpu::SurfaceTexture> {
        match self.surface.get_current_texture() {
            Ok(frame) => Some(frame),
            Err(wgpu::SurfaceError::Timeout | wgpu::SurfaceError::Other) => None,
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                self.surface.configure(&self.device, &self.surface_config);
                None
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                panic!("surface texture acquisition failed due to out-of-memory")
            }
        }
    }

    /// Acquire a surface texture, clear it to `color`, and present it.
    pub fn render_clear(&mut self, color: wgpu::Color) {
        let Some(frame) = self.acquire_surface_frame() else {
            return;
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("clear"),
            });

        {
            let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
        }

        self.queue.submit(Some(encoder.finish()));
        frame.present();
    }
}
