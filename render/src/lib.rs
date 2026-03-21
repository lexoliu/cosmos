#![forbid(unsafe_code)]

//! Phase 0 scaffold for the renderer crate.
//!
//! This crate intentionally exposes only placeholder types and minimal shader
//! assets wiring so the workspace can compile while the renderer is built out.

pub mod error {
    /// Errors produced by the renderer crate.
    #[derive(Debug, thiserror::Error)]
    pub enum RenderError {
        /// A not-yet-implemented code path was reached.
        #[error("unimplemented: {0}")]
        Unimplemented(&'static str),
    }
}

pub mod shader {
    /// Built-in WGSL sources shipped with the repository.
    ///
    /// These are included via `include_str!` so missing shader files fail at
    /// compile time.
    pub mod sources {
        /// Common WGSL snippet placeholders.
        pub mod common {
            #[must_use]
            pub fn types_wgsl() -> &'static str {
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../assets/shaders/common/types.wgsl"
                ))
            }

            #[must_use]
            pub fn math_wgsl() -> &'static str {
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../assets/shaders/common/math.wgsl"
                ))
            }

            #[must_use]
            pub fn color_wgsl() -> &'static str {
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../assets/shaders/common/color.wgsl"
                ))
            }
        }

        #[must_use]
        pub fn triangle_wgsl() -> &'static str {
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/triangle.wgsl"
            ))
        }

        #[must_use]
        pub fn compute_stub_wgsl() -> &'static str {
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/compute_stub.wgsl"
            ))
        }
    }
}

pub mod types {
    use crate::error::RenderError;

    /// Phase 0 placeholder renderer configuration.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct RenderConfig {
        /// Placeholder toggle. Will be replaced once presentation options are wired.
        pub vsync: bool,
    }

    impl Default for RenderConfig {
        fn default() -> Self {
            Self { vsync: true }
        }
    }

    /// Phase 0 placeholder renderer entry point.
    #[derive(Debug, Default)]
    pub struct Renderer;

    /// Phase 0 placeholder surface handle.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct SurfaceHandle;

    impl Renderer {
        /// Create a renderer bound to a surface.
        ///
        /// Phase 0 does not perform any initialization yet.
        pub fn new(
            _surface: SurfaceHandle,
            _config: RenderConfig,
        ) -> Result<Self, RenderError> {
            Err(RenderError::Unimplemented(
                "Renderer::new (Phase 0 scaffold)",
            ))
        }

        /// Render a frame.
        ///
        /// Phase 0 intentionally does nothing.
        pub fn render(&mut self) -> Result<(), RenderError> {
            Err(RenderError::Unimplemented(
                "Renderer::render (Phase 0 scaffold)",
            ))
        }
    }
}

pub use error::RenderError;
pub use types::{RenderConfig, Renderer, SurfaceHandle};
