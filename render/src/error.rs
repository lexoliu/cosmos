//! Typed renderer initialisation and surface configuration errors.

/// Errors returned while negotiating surface capabilities.
#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    /// The surface reported no supported texture formats.
    #[error("surface capabilities list is empty")]
    NoSurfaceFormats,
    /// The surface reported no supported presentation modes.
    #[error("surface present modes list is empty")]
    NoPresentModes,
    /// The surface reported no supported composite alpha modes.
    #[error("surface alpha modes list is empty")]
    NoAlphaModes,
}
