#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("surface capabilities list is empty")]
    NoSurfaceFormats,
    #[error("surface present modes list is empty")]
    NoPresentModes,
    #[error("surface alpha modes list is empty")]
    NoAlphaModes,
}
