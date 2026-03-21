#![forbid(unsafe_code)]

pub mod context;
pub mod error;
pub mod quality;
pub mod shader;

pub use context::{RenderContext, SurfaceConfig};
pub use error::RenderError;
pub use quality::{DynamicResolutionController, RenderScale};
