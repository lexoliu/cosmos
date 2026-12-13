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
    /// Primary S64 ray-march writing the G-buffer and centre interaction probe.
    Raymarch,
    /// Soft sun-disc shadow visibility pass.
    Shadow,
    /// `ReSTIR` direct illumination pass for directional sun and emissive voxels.
    RestirDi,
    /// Half-resolution `ReSTIR` diffuse global illumination pass.
    Gi,
    /// À-trous spatial/temporal denoiser pass.
    Denoise,
    /// Half-resolution GGX VNDF + Kulla-Conty specular reflection trace pass.
    Reflect,
    /// Full-resolution subsurface scattering thickness & transmission pass.
    Sss,
    /// Direct + indirect Cook-Torrance GGX shading resolve pass.
    Shade,
    /// Half-resolution volumetric sun shaft pass.
    Volumetric,
    /// Analytical Rayleigh/Mie sky, aerial perspective, and planet impostors.
    Atmosphere,
    /// Bright-pass bloom threshold extraction.
    BloomExtract,
    /// Bloom mip-chain downsample filter.
    BloomDownsample,
    /// Bloom mip-chain progressive upsample blend.
    BloomUpsample,
    /// Pupil eye-adaptation exposure reduction pass.
    Exposure,
    /// Final HDR/LDR composite pass.
    Composite,
    /// `ComputeTAAU` temporal anti-aliasing and upscaling pass.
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
        Self::Reflect,
        Self::Sss,
        Self::Shade,
        Self::Volumetric,
        Self::Atmosphere,
        Self::BloomExtract,
        Self::BloomDownsample,
        Self::BloomUpsample,
        Self::Exposure,
        Self::Composite,
        Self::Taau,
    ];

    /// Human-readable label for pipeline creation and diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Raymarch => "raymarch",
            Self::Shadow => "shadow",
            Self::RestirDi => "restir_di",
            Self::Gi => "gi",
            Self::Denoise => "denoise",
            Self::Reflect => "reflect",
            Self::Sss => "sss",
            Self::Shade => "shade",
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
            | Self::Sss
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

/// Dispatch resolution category for a compute render-graph pass.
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
