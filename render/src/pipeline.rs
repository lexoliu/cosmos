//! Inventory of the compute passes the render graph actually runs.
//!
//! Everything named here is built in `GraphPipelines::new`,
//! `AtmosphereSystem::new`, or `ParticleSystem::new` and dispatched in
//! `ComputePresenter::encode_game_graph`. Passes from spec 05 that are not yet
//! written are tracked in the specs, not mocked up here.

/// A compute pass in the graph, and the shader it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeShaderKind {
    AtmosphereLut,
    AerialPerspective,
    StarfieldGen,
    CloudNoiseGen,
    Raymarch,
    Shadow,
    Gi,
    Denoise,
    Shade,
    Reflect,
    Water,
    Atmosphere,
    Clouds,
    Volumetric,
    ParticleEmit,
    ParticleUpdate,
    ParticleRender,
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
        Self::AtmosphereLut,
        Self::AerialPerspective,
        Self::StarfieldGen,
        Self::CloudNoiseGen,
        Self::Raymarch,
        Self::Shadow,
        Self::Gi,
        Self::Denoise,
        Self::Shade,
        Self::Reflect,
        Self::Water,
        Self::Atmosphere,
        Self::Clouds,
        Self::Volumetric,
        Self::ParticleEmit,
        Self::ParticleUpdate,
        Self::ParticleRender,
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
            Self::AtmosphereLut => "atmosphere_lut",
            Self::AerialPerspective => "aerial_perspective",
            Self::StarfieldGen => "starfield_gen",
            Self::CloudNoiseGen => "cloud_noise_gen",
            Self::Raymarch => "raymarch",
            Self::Shadow => "shadow",
            Self::Gi => "gi",
            Self::Denoise => "denoise",
            Self::Shade => "shade",
            Self::Reflect => "reflect",
            Self::Water => "water",
            Self::Atmosphere => "atmosphere",
            Self::Clouds => "clouds",
            Self::Volumetric => "volumetric",
            Self::ParticleEmit => "particle_emit",
            Self::ParticleUpdate => "particle_update",
            Self::ParticleRender => "particle_render",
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
            | Self::Shade
            | Self::Water
            | Self::Atmosphere
            | Self::Clouds
            | Self::ParticleRender
            | Self::Composite
            | Self::Taau => ComputePassScale::Full,
            Self::Gi | Self::Denoise | Self::Reflect | Self::Volumetric => ComputePassScale::Half,
            Self::BloomExtract | Self::BloomDownsample | Self::BloomUpsample => {
                ComputePassScale::BloomMip
            }
            Self::AtmosphereLut
            | Self::AerialPerspective
            | Self::StarfieldGen
            | Self::CloudNoiseGen
            | Self::ParticleEmit
            | Self::ParticleUpdate => ComputePassScale::FixedVolume,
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
    /// Fixed-resolution LUT, froxel grid, cubemap, noise volume, or particle pool.
    FixedVolume,
    /// Parallel histogram + single-workgroup 64-bin reduction.
    Single,
}
