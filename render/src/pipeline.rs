//! Inventory of the compute passes the render graph actually runs.
//!
//! This list used to be a wish list. It declared eighteen passes — denoise,
//! clouds, water, subsurface scattering, aerial perspective, an atmosphere LUT
//! — whose WGSL files were empty `@compute` stubs that no pipeline was ever
//! created from, while omitting two bloom passes the graph really does
//! dispatch. `render_shader_compile` then "validated" the stubs, which compile
//! trivially, so the suite stayed green over a graph that was half fiction.
//!
//! Everything named here is built in `GraphPipelines::new` and dispatched in
//! `ComputePresenter::encode_game_graph`. Passes from spec 05 that are not yet
//! written are tracked in the specs, not mocked up here.

/// A compute pass in the graph, and the shader it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeShaderKind {
    Raymarch,
    Shadow,
    RestirDi,
    Gi,
    Denoise,
    Shade,
    Reflect,
    Volumetric,
    Atmosphere,
    BloomExtract,
    BloomDownsample,
    BloomUpsample,
    Exposure,
    Composite,
    Taau,
}

impl ComputeShaderKind {
    /// Every pass the graph runs, in dispatch order.
    pub const ALL: &'static [Self] = &[
        Self::Raymarch,
        Self::Shadow,
        Self::RestirDi,
        Self::Gi,
        Self::Denoise,
        Self::Shade,
        Self::Reflect,
        Self::Volumetric,
        Self::Atmosphere,
        Self::BloomExtract,
        Self::BloomDownsample,
        Self::BloomUpsample,
        Self::Exposure,
        Self::Composite,
        Self::Taau,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Raymarch => "raymarch",
            Self::Shadow => "shadow",
            Self::RestirDi => "restir_di",
            Self::Gi => "gi",
            Self::Denoise => "denoise",
            Self::Shade => "shade",
            Self::Reflect => "reflect",
            Self::Volumetric => "volumetric",
            Self::Atmosphere => "atmosphere",
            Self::BloomExtract => "bloom_extract",
            Self::BloomDownsample => "bloom_downsample",
            Self::BloomUpsample => "bloom_upsample",
            Self::Exposure => "exposure",
            Self::Composite => "composite",
            Self::Taau => "taau",
        }
    }

    /// Resolution this pass is dispatched at, relative to the internal render
    /// target. Bloom runs down its own mip chain and is sized per level.
    #[must_use]
    pub const fn scale(self) -> ComputePassScale {
        match self {
            Self::Raymarch
            | Self::Shadow
            | Self::RestirDi
            | Self::Shade
            | Self::Atmosphere
            | Self::Composite
            | Self::Taau => ComputePassScale::Full,
            Self::Gi | Self::Denoise | Self::Reflect | Self::Volumetric => ComputePassScale::Half,
            Self::BloomExtract | Self::BloomDownsample | Self::BloomUpsample => {
                ComputePassScale::BloomMip
            }
            Self::Exposure => ComputePassScale::Single,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePassScale {
    /// One thread per pixel of the internal render target.
    Full,
    /// One thread per 2x2 quad of the internal render target.
    Half,
    /// Sized by the bloom mip the dispatch targets.
    BloomMip,
    /// A single workgroup, for passes that reduce to one value.
    Single,
}
