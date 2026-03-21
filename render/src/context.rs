use wgpu::{CompositeAlphaMode, PresentMode, TextureFormat};

use crate::error::RenderError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceConfig {
    pub width: u32,
    pub height: u32,
    pub present_mode: PresentMode,
    pub format: TextureFormat,
    pub alpha_mode: CompositeAlphaMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderContext {
    pub surface: SurfaceConfig,
}

impl RenderContext {
    pub fn from_capabilities(
        width: u32,
        height: u32,
        capabilities: &wgpu::SurfaceCapabilities,
    ) -> Result<Self, RenderError> {
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(|format| *format == TextureFormat::Rgba16Float)
            .or_else(|| {
                capabilities
                    .formats
                    .iter()
                    .copied()
                    .find(TextureFormat::is_srgb)
            })
            .or_else(|| capabilities.formats.first().copied())
            .ok_or(RenderError::NoSurfaceFormats)?;

        let alpha_mode = capabilities
            .alpha_modes
            .first()
            .copied()
            .ok_or(RenderError::NoAlphaModes)?;

        let present_mode = if capabilities.present_modes.contains(&PresentMode::AutoVsync) {
            PresentMode::AutoVsync
        } else {
            capabilities.present_modes[0]
        };

        Ok(Self {
            surface: SurfaceConfig {
                width,
                height,
                present_mode,
                format,
                alpha_mode,
            },
        })
    }
}
