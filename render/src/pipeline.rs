//! Inventory of the compute passes the render graph actually runs.
//!
//! Everything named here is built in `GraphPipelines::new`,
//! `AtmosphereSystem::new`, or `ParticleSystem::new` and dispatched in
//! `ComputePresenter::encode_game_graph`. Passes from spec 05 that are not yet
//! written are tracked in the specs, not mocked up here.

/// A compute pass in the graph, and the shader it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeShaderKind {
    /// Precomputes per-planet 256x64 transmittance and 32x32 multi-scattering LUTs.
    AtmosphereLut,
    /// Updates the 160x90x64 temporal froxel aerial-perspective volume.
    AerialPerspective,
    /// Startup generator for the deterministic 1024^2 starfield cubemap.
    StarfieldGen,
    /// Startup generator for tileable 128^3/32^3 volumetric cloud noise volumes.
    CloudNoiseGen,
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
    /// Physical water surface waves, Fresnel reflection, Snell refraction, and underwater TIR.
    Water,
    /// Bruneton LUT sky, temporal froxel aerial perspective, starfield, and planet impostors.
    Atmosphere,
    /// Spherical-shell multi-scattered volumetric clouds driven by CPU weather map.
    Clouds,
    /// Half-resolution volumetric sun shaft pass.
    Volumetric,
    /// GPU compute particle emission from the 100k free-list pool.
    ParticleEmit,
    /// GPU compute particle simulation (radial gravity, wind, S64 collision, reclaim).
    ParticleUpdate,
    /// 16x16 screen-tile-binned back-to-front depth-sorted HDR particle render.
    ParticleRender,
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
        Self::AtmosphereLut,
        Self::AerialPerspective,
        Self::StarfieldGen,
        Self::CloudNoiseGen,
        Self::Raymarch,
        Self::Shadow,
        Self::RestirDi,
        Self::Gi,
        Self::Denoise,
        Self::Reflect,
        Self::Sss,
        Self::Shade,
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

    /// Human-readable label for pipeline creation and diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::AtmosphereLut => "atmosphere_lut",
            Self::AerialPerspective => "aerial_perspective",
            Self::StarfieldGen => "starfield_gen",
            Self::CloudNoiseGen => "cloud_noise_gen",
            Self::Raymarch => "raymarch",
            Self::Shadow => "shadow",
            Self::RestirDi => "restir_di",
            Self::Gi => "gi",
            Self::Denoise => "denoise",
            Self::Reflect => "reflect",
            Self::Sss => "sss",
            Self::Shade => "shade",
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
            | Self::RestirDi
            | Self::Sss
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

/// Dispatch resolution category for a compute render-graph pass.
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
