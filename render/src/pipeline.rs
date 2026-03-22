#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeShaderKind {
    Raymarch,
    Shade,
    Shadow,
    Gi,
    Denoise,
    Reflect,
    AtmosphereLut,
    Atmosphere,
    AerialPerspective,
    Water,
    ProceduralTex,
    Volumetric,
    Clouds,
    Upscale,
    Bloom,
    Exposure,
    Sss,
    Composite,
}

impl ComputeShaderKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Raymarch => "raymarch",
            Self::Shade => "shade",
            Self::Shadow => "shadow",
            Self::Gi => "gi",
            Self::Denoise => "denoise",
            Self::Reflect => "reflect",
            Self::AtmosphereLut => "atmosphere_lut",
            Self::Atmosphere => "atmosphere",
            Self::AerialPerspective => "aerial_perspective",
            Self::Water => "water",
            Self::ProceduralTex => "procedural_tex",
            Self::Volumetric => "volumetric",
            Self::Clouds => "clouds",
            Self::Upscale => "upscale",
            Self::Bloom => "bloom",
            Self::Exposure => "exposure",
            Self::Sss => "sss",
            Self::Composite => "composite",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePassScale {
    Full,
    Half,
    Quarter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputePipelineDesc {
    pub kind: ComputeShaderKind,
    pub label: &'static str,
    pub entry_point: &'static str,
    pub scale: ComputePassScale,
    pub uses_history: bool,
    pub hdr_output: bool,
}

impl ComputePipelineDesc {
    #[must_use]
    pub const fn new(kind: ComputeShaderKind, scale: ComputePassScale) -> Self {
        Self {
            kind,
            label: kind.label(),
            entry_point: "main",
            scale,
            uses_history: false,
            hdr_output: true,
        }
    }

    #[must_use]
    pub const fn with_history(mut self) -> Self {
        self.uses_history = true;
        self
    }

    #[must_use]
    pub const fn with_non_hdr_output(mut self) -> Self {
        self.hdr_output = false;
        self
    }
}

pub const PHASE_ONE_PIPELINES: &[ComputePipelineDesc] = &[
    ComputePipelineDesc::new(ComputeShaderKind::Raymarch, ComputePassScale::Full)
        .with_non_hdr_output(),
    ComputePipelineDesc::new(ComputeShaderKind::Shade, ComputePassScale::Full),
];

pub const PHASE_FIVE_PIPELINES: &[ComputePipelineDesc] = &[
    ComputePipelineDesc::new(ComputeShaderKind::Shadow, ComputePassScale::Full)
        .with_non_hdr_output(),
    ComputePipelineDesc::new(ComputeShaderKind::Gi, ComputePassScale::Half).with_history(),
    ComputePipelineDesc::new(ComputeShaderKind::Denoise, ComputePassScale::Half).with_history(),
    ComputePipelineDesc::new(ComputeShaderKind::Reflect, ComputePassScale::Half).with_history(),
    ComputePipelineDesc::new(ComputeShaderKind::AtmosphereLut, ComputePassScale::Quarter)
        .with_non_hdr_output(),
    ComputePipelineDesc::new(ComputeShaderKind::Atmosphere, ComputePassScale::Full),
    ComputePipelineDesc::new(ComputeShaderKind::AerialPerspective, ComputePassScale::Half)
        .with_history(),
    ComputePipelineDesc::new(ComputeShaderKind::Water, ComputePassScale::Full),
    ComputePipelineDesc::new(ComputeShaderKind::ProceduralTex, ComputePassScale::Full)
        .with_non_hdr_output(),
    ComputePipelineDesc::new(ComputeShaderKind::Volumetric, ComputePassScale::Half).with_history(),
    ComputePipelineDesc::new(ComputeShaderKind::Clouds, ComputePassScale::Half).with_history(),
    ComputePipelineDesc::new(ComputeShaderKind::Upscale, ComputePassScale::Full).with_history(),
    ComputePipelineDesc::new(ComputeShaderKind::Bloom, ComputePassScale::Half),
    ComputePipelineDesc::new(ComputeShaderKind::Exposure, ComputePassScale::Quarter)
        .with_non_hdr_output(),
    ComputePipelineDesc::new(ComputeShaderKind::Sss, ComputePassScale::Half),
    ComputePipelineDesc::new(ComputeShaderKind::Composite, ComputePassScale::Full)
        .with_non_hdr_output(),
];

pub const ALL_COMPUTE_PIPELINES: &[ComputePipelineDesc] = &[
    PHASE_ONE_PIPELINES[0],
    PHASE_ONE_PIPELINES[1],
    PHASE_FIVE_PIPELINES[0],
    PHASE_FIVE_PIPELINES[1],
    PHASE_FIVE_PIPELINES[2],
    PHASE_FIVE_PIPELINES[3],
    PHASE_FIVE_PIPELINES[4],
    PHASE_FIVE_PIPELINES[5],
    PHASE_FIVE_PIPELINES[6],
    PHASE_FIVE_PIPELINES[7],
    PHASE_FIVE_PIPELINES[8],
    PHASE_FIVE_PIPELINES[9],
    PHASE_FIVE_PIPELINES[10],
    PHASE_FIVE_PIPELINES[11],
    PHASE_FIVE_PIPELINES[12],
    PHASE_FIVE_PIPELINES[13],
    PHASE_FIVE_PIPELINES[14],
    PHASE_FIVE_PIPELINES[15],
];
