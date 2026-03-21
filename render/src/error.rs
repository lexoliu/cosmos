#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("surface capabilities list is empty")]
    NoSurfaceFormats,
    #[error("surface alpha modes list is empty")]
    NoAlphaModes,
}
