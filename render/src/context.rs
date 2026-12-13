//! Surface capability negotiation and swapchain configuration.

use wgpu::{CompositeAlphaMode, PresentMode, TextureFormat};

use crate::error::RenderError;

/// Negotiated swapchain surface configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceConfig {
    /// Surface width in physical pixels.
    pub width: u32,
    /// Surface height in physical pixels.
    pub height: u32,
    /// Selected presentation mode (vsync or low-latency).
    pub present_mode: PresentMode,
    /// Selected swapchain texture format.
    pub format: TextureFormat,
    /// Selected composite alpha mode.
    pub alpha_mode: CompositeAlphaMode,
}

/// High-level render surface context derived from adapter capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderContext {
    /// Active surface configuration.
    pub surface: SurfaceConfig,
}

impl RenderContext {
    /// Negotiate a [`RenderContext`] from `wgpu::SurfaceCapabilities`, preferring
    /// `Rgba16Float` HDR and falling back to sRGB formats.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError`] if the surface reports no formats, alpha modes,
    /// or present modes.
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

        let present_mode = select_present_mode(&capabilities.present_modes, true)?;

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

/// Pick the preferred [`PresentMode`] for `vsync_enabled` from `present_modes`.
///
/// # Errors
///
/// Returns [`RenderError::NoPresentModes`] if `present_modes` is empty.
pub fn select_present_mode(
    present_modes: &[PresentMode],
    vsync_enabled: bool,
) -> Result<PresentMode, RenderError> {
    let preferred = if vsync_enabled {
        [PresentMode::AutoVsync, PresentMode::Fifo]
    } else {
        [PresentMode::AutoNoVsync, PresentMode::Immediate]
    };
    preferred
        .into_iter()
        .find(|mode| present_modes.contains(mode))
        .or_else(|| present_modes.first().copied())
        .ok_or(RenderError::NoPresentModes)
}

#[cfg(test)]
mod tests {
    use wgpu::PresentMode;

    use super::select_present_mode;

    #[test]
    fn select_present_mode_prefers_vsync_when_enabled() {
        let mode = select_present_mode(&[PresentMode::Immediate, PresentMode::AutoVsync], true)
            .expect("select vsync mode");
        assert_eq!(mode, PresentMode::AutoVsync);
    }

    #[test]
    fn select_present_mode_prefers_low_latency_when_vsync_disabled() {
        let mode = select_present_mode(&[PresentMode::Fifo, PresentMode::AutoNoVsync], false)
            .expect("select no-vsync mode");
        assert_eq!(mode, PresentMode::AutoNoVsync);
    }
}
