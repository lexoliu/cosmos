use crate::pipeline::ComputeShaderKind;

pub mod sources {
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

        #[must_use]
        pub fn dda_wgsl() -> &'static str {
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/common/dda.wgsl"
            ))
        }

        #[must_use]
        pub fn noise_wgsl() -> &'static str {
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../assets/shaders/common/noise.wgsl"
            ))
        }
    }

    #[must_use]
    pub fn raymarch_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/raymarch.wgsl"
        ))
    }

    #[must_use]
    pub fn shade_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/shade.wgsl"
        ))
    }

    #[must_use]
    pub fn shadow_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/shadow.wgsl"
        ))
    }

    #[must_use]
    pub fn gi_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/gi.wgsl"
        ))
    }

    #[must_use]
    pub fn denoise_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/denoise.wgsl"
        ))
    }

    #[must_use]
    pub fn reflect_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/reflect.wgsl"
        ))
    }

    #[must_use]
    pub fn atmosphere_lut_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/atmosphere_lut.wgsl"
        ))
    }

    #[must_use]
    pub fn atmosphere_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/atmosphere.wgsl"
        ))
    }

    #[must_use]
    pub fn aerial_perspective_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/aerial_perspective.wgsl"
        ))
    }

    #[must_use]
    pub fn water_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/water.wgsl"
        ))
    }

    #[must_use]
    pub fn procedural_tex_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/procedural_tex.wgsl"
        ))
    }

    #[must_use]
    pub fn volumetric_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/volumetric.wgsl"
        ))
    }

    #[must_use]
    pub fn clouds_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/clouds.wgsl"
        ))
    }

    #[must_use]
    pub fn upscale_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/upscale.wgsl"
        ))
    }

    #[must_use]
    pub fn bloom_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/bloom.wgsl"
        ))
    }

    #[must_use]
    pub fn exposure_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/exposure.wgsl"
        ))
    }

    #[must_use]
    pub fn sss_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/sss.wgsl"
        ))
    }

    #[must_use]
    pub fn composite_wgsl() -> &'static str {
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../assets/shaders/composite.wgsl"
        ))
    }
}

#[must_use]
pub fn source_for(kind: ComputeShaderKind) -> &'static str {
    match kind {
        ComputeShaderKind::Raymarch => sources::raymarch_wgsl(),
        ComputeShaderKind::Shade => sources::shade_wgsl(),
        ComputeShaderKind::Shadow => sources::shadow_wgsl(),
        ComputeShaderKind::Gi => sources::gi_wgsl(),
        ComputeShaderKind::Denoise => sources::denoise_wgsl(),
        ComputeShaderKind::Reflect => sources::reflect_wgsl(),
        ComputeShaderKind::AtmosphereLut => sources::atmosphere_lut_wgsl(),
        ComputeShaderKind::Atmosphere => sources::atmosphere_wgsl(),
        ComputeShaderKind::AerialPerspective => sources::aerial_perspective_wgsl(),
        ComputeShaderKind::Water => sources::water_wgsl(),
        ComputeShaderKind::ProceduralTex => sources::procedural_tex_wgsl(),
        ComputeShaderKind::Volumetric => sources::volumetric_wgsl(),
        ComputeShaderKind::Clouds => sources::clouds_wgsl(),
        ComputeShaderKind::Upscale => sources::upscale_wgsl(),
        ComputeShaderKind::Bloom => sources::bloom_wgsl(),
        ComputeShaderKind::Exposure => sources::exposure_wgsl(),
        ComputeShaderKind::Sss => sources::sss_wgsl(),
        ComputeShaderKind::Composite => sources::composite_wgsl(),
    }
}
