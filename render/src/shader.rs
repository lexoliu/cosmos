use crate::pipeline::ComputeShaderKind;

macro_rules! shader_source {
    ($relative:literal) => {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/",
            $relative
        ))
    };
}

pub mod sources {
    pub mod common {
        pub const TYPES_WGSL: &str = shader_source!("common/types.wgsl");
        pub const MATH_WGSL: &str = shader_source!("common/math.wgsl");
        pub const COLOR_WGSL: &str = shader_source!("common/color.wgsl");
        pub const DDA_WGSL: &str = shader_source!("common/dda.wgsl");
        pub const NOISE_WGSL: &str = shader_source!("common/noise.wgsl");
    }

    pub const RAYMARCH_WGSL: &str = shader_source!("raymarch.wgsl");
    pub const SHADE_WGSL: &str = shader_source!("shade.wgsl");
    pub const SHADOW_WGSL: &str = shader_source!("shadow.wgsl");
    pub const GI_WGSL: &str = shader_source!("gi.wgsl");
    pub const DENOISE_WGSL: &str = shader_source!("denoise.wgsl");
    pub const REFLECT_WGSL: &str = shader_source!("reflect.wgsl");
    pub const ATMOSPHERE_LUT_WGSL: &str = shader_source!("atmosphere_lut.wgsl");
    pub const ATMOSPHERE_WGSL: &str = shader_source!("atmosphere.wgsl");
    pub const AERIAL_PERSPECTIVE_WGSL: &str = shader_source!("aerial_perspective.wgsl");
    pub const WATER_WGSL: &str = shader_source!("water.wgsl");
    pub const PROCEDURAL_TEX_WGSL: &str = shader_source!("procedural_tex.wgsl");
    pub const VOLUMETRIC_WGSL: &str = shader_source!("volumetric.wgsl");
    pub const CLOUDS_WGSL: &str = shader_source!("clouds.wgsl");
    pub const UPSCALE_WGSL: &str = shader_source!("upscale.wgsl");
    pub const BLOOM_WGSL: &str = shader_source!("bloom.wgsl");
    pub const EXPOSURE_WGSL: &str = shader_source!("exposure.wgsl");
    pub const SSS_WGSL: &str = shader_source!("sss.wgsl");
    pub const COMPOSITE_WGSL: &str = shader_source!("composite.wgsl");
}

#[must_use]
pub const fn source_for(kind: ComputeShaderKind) -> &'static str {
    match kind {
        ComputeShaderKind::Raymarch => sources::RAYMARCH_WGSL,
        ComputeShaderKind::Shade => sources::SHADE_WGSL,
        ComputeShaderKind::Shadow => sources::SHADOW_WGSL,
        ComputeShaderKind::Gi => sources::GI_WGSL,
        ComputeShaderKind::Denoise => sources::DENOISE_WGSL,
        ComputeShaderKind::Reflect => sources::REFLECT_WGSL,
        ComputeShaderKind::AtmosphereLut => sources::ATMOSPHERE_LUT_WGSL,
        ComputeShaderKind::Atmosphere => sources::ATMOSPHERE_WGSL,
        ComputeShaderKind::AerialPerspective => sources::AERIAL_PERSPECTIVE_WGSL,
        ComputeShaderKind::Water => sources::WATER_WGSL,
        ComputeShaderKind::ProceduralTex => sources::PROCEDURAL_TEX_WGSL,
        ComputeShaderKind::Volumetric => sources::VOLUMETRIC_WGSL,
        ComputeShaderKind::Clouds => sources::CLOUDS_WGSL,
        ComputeShaderKind::Upscale => sources::UPSCALE_WGSL,
        ComputeShaderKind::Bloom => sources::BLOOM_WGSL,
        ComputeShaderKind::Exposure => sources::EXPOSURE_WGSL,
        ComputeShaderKind::Sss => sources::SSS_WGSL,
        ComputeShaderKind::Composite => sources::COMPOSITE_WGSL,
    }
}
