#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeShaderKind {
    Raymarch,
    Shade,
    Shadow,
    Gi,
    Denoise,
    Reflect,
    Atmosphere,
    Water,
    ProceduralTex,
    Volumetric,
    Upscale,
    Composite,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputePipelineDesc {
    pub kind: ComputeShaderKind,
    pub label: &'static str,
    pub entry_point: &'static str,
}

impl ComputePipelineDesc {
    #[must_use]
    pub const fn new(kind: ComputeShaderKind, label: &'static str) -> Self {
        Self {
            kind,
            label,
            entry_point: "main",
        }
    }
}

pub const PHASE_ONE_PIPELINES: &[ComputePipelineDesc] = &[
    ComputePipelineDesc::new(ComputeShaderKind::Raymarch, "raymarch"),
    ComputePipelineDesc::new(ComputeShaderKind::Shade, "shade"),
];
