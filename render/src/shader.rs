//! WGSL sources, embedded at compile time, with `//!include` resolution.
//!
//! Passes that share logic — above all the voxel scene traversal every ray
//! march needs — pull it in with a directive rather than each keeping a copy:
//!
//! ```wgsl
//! //!include "common/scene.wgsl"
//! ```
//!
//! Includes are resolved against the fixed table in [`INCLUDES`], so a shader
//! can only pull in a module that was embedded at compile time; there is no
//! filesystem access at runtime and no path traversal to worry about.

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

/// Embedded WGSL source constants for compute passes and presentation variants.
pub mod sources {
    /// Reverse-Z input for the native temporal upscaler.
    pub const METALFX_DEPTH_WGSL: &str = shader_source!("metalfx_depth.wgsl");
    /// Shared WGSL include modules expanded via `//!include`.
    pub mod common {
        /// Shared `Params`, `InteractionProbe`, and normal encoding helpers.
        pub const TYPES_WGSL: &str = shader_source!("common/types.wgsl");
        /// Procedural 3D noise and surface detail helpers.
        pub const NOISE_WGSL: &str = shader_source!("common/noise.wgsl");
        /// Shared S64 scene buffer decode and LOD-aware ray traversal.
        pub const SCENE_WGSL: &str = shader_source!("common/scene.wgsl");
        /// GPU material optical palette lookups.
        pub const MATERIAL_WGSL: &str = shader_source!("common/material.wgsl");
        /// Camera basis, view ray generation, and sun direction helpers.
        pub const CAMERA_WGSL: &str = shader_source!("common/camera.wgsl");
        /// Analytical Rayleigh/Mie sky and aerial perspective functions.
        pub const SKY_WGSL: &str = shader_source!("common/sky.wgsl");
        pub(in crate::shader) const BLOOM_WGSL: &str = shader_source!("common/bloom.wgsl");
        pub(in crate::shader) const RADIANCE_WGSL: &str = shader_source!("common/radiance.wgsl");
        /// Homogeneous air integration shared by primary and reference views.
        pub const AIR_WGSL: &str = shader_source!("common/air.wgsl");
        /// Shared planetary horizon, celestial bodies and sky integration.
        pub const CELESTIAL_WGSL: &str = shader_source!("common/celestial.wgsl");
        /// Weather-driven, wind-advected cloud density and light transport.
        pub const CLOUD_WGSL: &str = shader_source!("common/cloud.wgsl");
        /// Equal-area directions for the reflected sky and sun visibility.
        pub const CLOUD_PROJECTION_WGSL: &str = shader_source!("common/cloud_projection.wgsl");
        /// Filtered cloud illumination sampled by surface and volume passes.
        pub const CLOUD_LIGHT_WGSL: &str = shader_source!("common/cloud_light.wgsl");
        /// Dispersive water interfaces, surface waves and submerged scene traversal.
        pub const WATER_WGSL: &str = shader_source!("common/water.wgsl");
        pub(in crate::shader) const ICE_SKY_WGSL: &str = shader_source!("common/ice_sky.wgsl");
        pub(in crate::shader) const CRYSTAL_WGSL: &str = shader_source!("common/crystal.wgsl");
        pub(in crate::shader) const ICE_WORK_WGSL: &str = shader_source!("common/ice_work.wgsl");
        pub(in crate::shader) const ICE_QUEUE_WGSL: &str = shader_source!("common/ice_queue.wgsl");
        /// `AgX` tone-mapping matrices, curve, and vignette.
        pub const TONEMAP_WGSL: &str = shader_source!("common/tonemap.wgsl");
        /// Corner visibility for opaque and submerged surfaces.
        pub(in crate::shader) const VOXEL_AO_WGSL: &str = shader_source!("common/voxel_ao.wgsl");
        /// Shared Cook-Torrance GGX BRDF, solar irradiance, and MIS helpers.
        pub const BRDF_WGSL: &str = shader_source!("common/brdf.wgsl");
        /// Kulla-Conty 32x32 `R16Float` multi-scattering LUT bindings and lookup helpers.
        pub const KULLA_CONTY_WGSL: &str = shader_source!("common/kulla_conty.wgsl");
        /// Heitz (2018) GGX VNDF importance sampling and PDF utilities.
        pub const IMPORTANCE_SAMPLE_WGSL: &str = shader_source!("common/importance_sample.wgsl");
        /// Spatiotemporal blue-noise (`STBN`) sampling helpers.
        pub const STBN_WGSL: &str = shader_source!("common/stbn.wgsl");
        /// Shared GPU light table, Cook-Torrance BRDF, and `ReSTIR` DI/GI helpers.
        pub const RESTIR_WGSL: &str = shader_source!("common/restir.wgsl");
        /// Shared inward S64 thickness + Beer-Lambert subsurface scattering helpers.
        pub const SSS_WGSL: &str = shader_source!("common/sss.wgsl");
        /// Depth-occluded 3D voxel selection hairline outline helpers.
        pub const SELECTION_WGSL: &str = shader_source!("common/selection.wgsl");
    }

    /// Seamless 3D triplanar procedural textures, tetrahedral normal perturbation, and POM.
    pub const PROCEDURAL_TEX_WGSL: &str = shader_source!("procedural_tex.wgsl");
    /// Primary S64 ray-march compute shader.
    pub const RAYMARCH_WGSL: &str = shader_source!("raymarch.wgsl");
    /// Built-in `REFERENCE_MODE` multi-bounce compute path tracer.
    pub const REFERENCE_PATHTRACE_WGSL: &str = shader_source!("reference_pathtrace.wgsl");
    /// Direct + indirect Cook-Torrance GGX shading compute shader.
    pub const SHADE_WGSL: &str = shader_source!("shade.wgsl");
    /// Soft sun-disc shadow visibility compute shader.
    pub const SHADOW_WGSL: &str = shader_source!("shadow.wgsl");
    /// `ReSTIR` direct illumination compute shader for sun and emissive voxels.
    pub const RESTIR_DI_WGSL: &str = shader_source!("restir_di.wgsl");
    /// Half-resolution `ReSTIR` global illumination compute shader.
    pub const GI_WGSL: &str = shader_source!("gi.wgsl");
    /// À-trous spatial/temporal denoiser compute shader.
    pub const DENOISE_WGSL: &str = shader_source!("denoise.wgsl");
    /// Half-resolution GGX VNDF + Kulla-Conty specular reflection compute shader.
    pub const REFLECT_WGSL: &str = shader_source!("reflect.wgsl");
    /// Full-resolution inward S64 subsurface scattering compute shader.
    pub const SSS_WGSL: &str = shader_source!("sss.wgsl");
    /// Physically-based water surface waves, refraction, absorption, and TIR shader.
    pub const WATER_WGSL: &str = shader_source!("water.wgsl");
    /// Per-planet Bruneton/Hillaire transmittance and multi-scattering LUT precompute shader.
    pub const ATMOSPHERE_LUT_WGSL: &str = shader_source!("atmosphere_lut.wgsl");
    /// 160x90x64 temporal froxel aerial-perspective compute shader.
    pub const AERIAL_PERSPECTIVE_WGSL: &str = shader_source!("aerial_perspective.wgsl");
    /// Deterministic startup 1024^2 starfield cubemap compute shader.
    pub const STARFIELD_GEN_WGSL: &str = shader_source!("starfield_gen.wgsl");
    /// Startup tileable 128^3/32^3 volumetric cloud noise generator shader.
    pub const CLOUD_NOISE_GEN_WGSL: &str = shader_source!("cloud_noise_gen.wgsl");
    /// Bruneton LUT sky, froxel aerial perspective, starfield, and planet impostor shader.
    pub const ATMOSPHERE_WGSL: &str = shader_source!("atmosphere.wgsl");
    /// Spherical-shell multi-scattered volumetric clouds compute shader.
    pub const CLOUDS_WGSL: &str = shader_source!("clouds.wgsl");
    /// Half-resolution volumetric sun shaft compute shader.
    pub const VOLUMETRIC_WGSL: &str = shader_source!("volumetric.wgsl");
    /// 100k free-list GPU compute particle emission shader.
    pub const PARTICLE_EMIT_WGSL: &str = shader_source!("particle_emit.wgsl");
    /// GPU compute particle simulation (gravity, wind, S64 collision) shader.
    pub const PARTICLE_UPDATE_WGSL: &str = shader_source!("particle_update.wgsl");
    /// 16x16 screen-tile-binned depth-sorted HDR particle render shader.
    pub const PARTICLE_RENDER_WGSL: &str = shader_source!("particle_render.wgsl");
    /// Bloom threshold extraction compute shader.
    pub const BLOOM_WGSL: &str = shader_source!("bloom.wgsl");
    /// Bloom mip-chain downsample compute shader.
    pub const BLOOM_DOWNSAMPLE_WGSL: &str = shader_source!("bloom_downsample.wgsl");
    /// Bloom mip-chain upsample blend compute shader.
    pub const BLOOM_UPSAMPLE_WGSL: &str = shader_source!("bloom_upsample.wgsl");
    /// Pupil eye-adaptation exposure reduction compute shader.
    pub const EXPOSURE_WGSL: &str = shader_source!("exposure.wgsl");
    /// LDR `AgX` composite compute shader for 8-bit sRGB swapchains.
    pub const COMPOSITE_WGSL: &str = shader_source!("composite.wgsl");
    /// Linear scRGB HDR composite compute shader for `Rgba16Float` swapchains.
    pub const COMPOSITE_RGBA16F_WGSL: &str = shader_source!("composite_rgba16f.wgsl");
    /// `ComputeTAAU` temporal upscaling compute shader.
    pub const TAAU_WGSL: &str = shader_source!("taau.wgsl");
    /// Non-game backdrop shader for 8-bit sRGB swapchains.
    pub const PRESENT_BGRA8_WGSL: &str = shader_source!("present_bgra8.wgsl");
    /// Non-game backdrop shader for `Rgba16Float` swapchains.
    pub const PRESENT_RGBA16F_WGSL: &str = shader_source!("present_rgba16f.wgsl");
    /// Present upscale and `BGRA8` byte-order packing compute shader.
    pub const PRESENT_UPSCALE_BGRA8_WGSL: &str = shader_source!("present_upscale_bgra8.wgsl");
    /// Present upscale and `RGBA8` byte-order packing compute shader.
    pub const PRESENT_UPSCALE_RGBA8_WGSL: &str = shader_source!("present_upscale_rgba8.wgsl");
    /// Present upscale and `Rgba16Float` half-float packing compute shader.
    pub const PRESENT_UPSCALE_RGBA16F_WGSL: &str = shader_source!("present_upscale_rgba16f.wgsl");
}

/// Include name to embedded source. A directive naming anything outside this
/// table is a build-time authoring mistake and panics.
const INCLUDES: &[(&str, &str)] = &[
    ("common/types.wgsl", sources::common::TYPES_WGSL),
    ("common/noise.wgsl", sources::common::NOISE_WGSL),
    ("common/scene.wgsl", sources::common::SCENE_WGSL),
    ("common/material.wgsl", sources::common::MATERIAL_WGSL),
    ("common/camera.wgsl", sources::common::CAMERA_WGSL),
    ("common/sky.wgsl", sources::common::SKY_WGSL),
    ("common/bloom.wgsl", sources::common::BLOOM_WGSL),
    ("common/radiance.wgsl", sources::common::RADIANCE_WGSL),
    ("common/air.wgsl", sources::common::AIR_WGSL),
    ("common/celestial.wgsl", sources::common::CELESTIAL_WGSL),
    ("common/cloud.wgsl", sources::common::CLOUD_WGSL),
    (
        "common/cloud_projection.wgsl",
        sources::common::CLOUD_PROJECTION_WGSL,
    ),
    ("common/cloud_light.wgsl", sources::common::CLOUD_LIGHT_WGSL),
    ("common/water.wgsl", sources::common::WATER_WGSL),
    ("common/ice_sky.wgsl", sources::common::ICE_SKY_WGSL),
    ("common/crystal.wgsl", sources::common::CRYSTAL_WGSL),
    ("common/ice_work.wgsl", sources::common::ICE_WORK_WGSL),
    (
        "common/ice_slots.wgsl",
        shader_source!("common/ice_slots.wgsl"),
    ),
    ("common/ice_queue.wgsl", sources::common::ICE_QUEUE_WGSL),
    ("common/tonemap.wgsl", sources::common::TONEMAP_WGSL),
    ("common/brdf.wgsl", sources::common::BRDF_WGSL),
    ("common/voxel_ao.wgsl", sources::common::VOXEL_AO_WGSL),
    ("common/kulla_conty.wgsl", sources::common::KULLA_CONTY_WGSL),
    (
        "common/importance_sample.wgsl",
        sources::common::IMPORTANCE_SAMPLE_WGSL,
    ),
    ("common/stbn.wgsl", sources::common::STBN_WGSL),
    ("common/restir.wgsl", sources::common::RESTIR_WGSL),
    ("common/sss.wgsl", sources::common::SSS_WGSL),
    ("common/selection.wgsl", sources::common::SELECTION_WGSL),
    ("procedural_tex.wgsl", sources::PROCEDURAL_TEX_WGSL),
];

const INCLUDE_PREFIX: &str = "//!include";

/// The include name on a directive line, or `None` for any other line.
fn include_target(line: &str) -> Option<&str> {
    let rest = line.trim().strip_prefix(INCLUDE_PREFIX)?;
    let quoted = rest.trim();
    quoted
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
}

fn include_source(name: &str) -> &'static str {
    INCLUDES
        .iter()
        .find(|(include, _)| *include == name)
        .map_or_else(
            || panic!("shader include {name:?} is not a known common module"),
            |(_, source)| *source,
        )
}

/// Expand every `//!include` directive in `source`.
///
/// Includes are expanded once each, in first-seen order, so a module pulled in
/// by two different passes of the same shader does not produce duplicate WGSL
/// declarations. Expansion is a single pass: common modules are leaves and do
/// not themselves include.
#[must_use]
pub fn resolve_includes(source: &str) -> String {
    resolve_for_features(source, wgpu::Features::empty())
}

pub(crate) fn resolve_for_features(source: &str, features: wgpu::Features) -> String {
    let mut expanded = Vec::new();
    let mut out = String::with_capacity(source.len());
    for line in source.lines() {
        if let Some(name) = include_target(line) {
            if expanded.contains(&name) {
                continue;
            }
            expanded.push(name);
            let body =
                if name == "common/ice_slots.wgsl" && features.contains(wgpu::Features::SUBGROUP) {
                    shader_source!("common/ice_subgroups.wgsl")
                } else {
                    include_source(name)
                };
            out.push_str(body);
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

/// Raw embedded WGSL source for compute pass `kind` before include expansion.
#[must_use]
pub const fn source_for(kind: ComputeShaderKind) -> &'static str {
    match kind {
        ComputeShaderKind::AtmosphereLut => sources::ATMOSPHERE_LUT_WGSL,
        ComputeShaderKind::AerialPerspective => sources::AERIAL_PERSPECTIVE_WGSL,
        ComputeShaderKind::StarfieldGen => sources::STARFIELD_GEN_WGSL,
        ComputeShaderKind::CloudNoiseGen => sources::CLOUD_NOISE_GEN_WGSL,
        ComputeShaderKind::Raymarch => sources::RAYMARCH_WGSL,
        ComputeShaderKind::Shadow => sources::SHADOW_WGSL,
        ComputeShaderKind::RestirDi => sources::RESTIR_DI_WGSL,
        ComputeShaderKind::Gi => sources::GI_WGSL,
        ComputeShaderKind::Denoise => sources::DENOISE_WGSL,
        ComputeShaderKind::Reflect => sources::REFLECT_WGSL,
        ComputeShaderKind::Sss => sources::SSS_WGSL,
        ComputeShaderKind::Shade => sources::SHADE_WGSL,
        ComputeShaderKind::Water => sources::WATER_WGSL,
        ComputeShaderKind::Atmosphere => sources::ATMOSPHERE_WGSL,
        ComputeShaderKind::Clouds => sources::CLOUDS_WGSL,
        ComputeShaderKind::Volumetric => sources::VOLUMETRIC_WGSL,
        ComputeShaderKind::ParticleEmit => sources::PARTICLE_EMIT_WGSL,
        ComputeShaderKind::ParticleUpdate => sources::PARTICLE_UPDATE_WGSL,
        ComputeShaderKind::ParticleRender => sources::PARTICLE_RENDER_WGSL,
        ComputeShaderKind::BloomExtract => sources::BLOOM_WGSL,
        ComputeShaderKind::BloomDownsample => sources::BLOOM_DOWNSAMPLE_WGSL,
        ComputeShaderKind::BloomUpsample => sources::BLOOM_UPSAMPLE_WGSL,
        ComputeShaderKind::Exposure => sources::EXPOSURE_WGSL,
        ComputeShaderKind::Composite => sources::COMPOSITE_WGSL,
        ComputeShaderKind::Taau => sources::TAAU_WGSL,
    }
}

/// Include-resolved source for a pass, ready to hand to `create_shader_module`.
#[must_use]
pub fn resolved_source_for(kind: ComputeShaderKind) -> String {
    resolve_includes(source_for(kind))
}

/// Include-resolved source for the `REFERENCE_MODE` compute path tracer.
#[must_use]
pub fn resolved_reference_source() -> String {
    resolve_includes(sources::REFERENCE_PATHTRACE_WGSL)
}

#[cfg(test)]
mod tests {
    use super::{
        ComputeShaderKind, INCLUDES, include_target, resolve_includes, resolved_source_for, sources,
    };

    #[test]
    fn include_target_reads_quoted_names_only() {
        assert_eq!(
            include_target("//!include \"common/scene.wgsl\""),
            Some("common/scene.wgsl")
        );
        assert_eq!(
            include_target("    //!include \"common/math.wgsl\"  "),
            Some("common/math.wgsl")
        );
        assert_eq!(include_target("// a normal comment"), None);
        assert_eq!(include_target("fn main() {}"), None);
        // Unquoted directives are not silently treated as an include.
        assert_eq!(include_target("//!include common/scene.wgsl"), None);
    }

    #[test]
    fn resolve_includes_substitutes_the_module_body() {
        let resolved = resolve_includes("//!include \"common/scene.wgsl\"\nfn main() {}\n");
        assert!(resolved.contains("fn sample_scene("));
        assert!(resolved.contains("fn main() {}"));
        assert!(!resolved.contains("//!include"));
    }

    #[test]
    fn repeated_includes_are_expanded_once() {
        let resolved = resolve_includes(
            "//!include \"common/scene.wgsl\"\n//!include \"common/scene.wgsl\"\n",
        );
        assert_eq!(resolved.matches("fn sample_scene(").count(), 1);
    }

    #[test]
    fn lines_without_directives_pass_through_unchanged() {
        let source = "struct Params {\n    width: u32,\n}\n";
        assert_eq!(resolve_includes(source), source);
    }

    #[test]
    fn both_ice_queue_paths_validate_with_their_device_features() {
        for source in [sources::REFLECT_WGSL, sources::WATER_WGSL] {
            for features in [wgpu::Features::empty(), wgpu::Features::SUBGROUP] {
                let text = super::resolve_for_features(source, features);
                let module = naga::front::wgsl::parse_str(&text).unwrap();
                let mut caps = naga::valid::Capabilities::all();
                caps.set(
                    naga::valid::Capabilities::SUBGROUP,
                    features.contains(wgpu::Features::SUBGROUP),
                );
                let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
                    .validate(&module);
                info.unwrap();
                assert_eq!(
                    text.contains("subgroupExclusiveAdd"),
                    features.contains(wgpu::Features::SUBGROUP)
                );
            }
        }
    }

    #[test]
    fn every_include_name_resolves() {
        for (name, source) in INCLUDES {
            assert!(!source.is_empty(), "include {name} is empty");
            let resolved = resolve_includes(&format!("//!include \"{name}\"\n"));
            assert!(!resolved.trim().is_empty(), "include {name} resolved empty");
        }
    }

    /// Every pass that traverses the world must pull in the shared module and
    /// must not declare its own `scene_words` binding or decode helpers.
    #[test]
    fn scene_passes_use_the_shared_traversal_module() {
        let traversal_passes = [
            ("raymarch", sources::RAYMARCH_WGSL),
            ("shade", sources::SHADE_WGSL),
            ("shadow", sources::SHADOW_WGSL),
            ("restir_di", sources::RESTIR_DI_WGSL),
            ("gi", sources::GI_WGSL),
            ("reflect", sources::REFLECT_WGSL),
            ("sss", sources::SSS_WGSL),
            ("water", sources::WATER_WGSL),
            ("volumetric", sources::VOLUMETRIC_WGSL),
            ("particle_update", sources::PARTICLE_UPDATE_WGSL),
            ("reference_pathtrace", sources::REFERENCE_PATHTRACE_WGSL),
        ];
        for (label, source) in traversal_passes {
            assert!(
                source.contains("//!include \"common/scene.wgsl\""),
                "{label}.wgsl does not include the shared scene module"
            );
            assert!(
                !source.contains("var<storage, read> scene_words"),
                "{label}.wgsl declares scene_words itself instead of using the include"
            );
            assert!(
                !source.contains("fn sample_scene("),
                "{label}.wgsl carries its own copy of sample_scene"
            );
        }
    }

    #[test]
    fn resolved_sources_have_no_unexpanded_directives() {
        for kind in ComputeShaderKind::ALL {
            let resolved = resolved_source_for(*kind);
            assert!(
                !resolved.contains("//!include"),
                "{kind:?} still has an unexpanded include"
            );
        }
        let reference = super::resolved_reference_source();
        assert!(
            !reference.contains("//!include"),
            "reference_pathtrace still has an unexpanded include"
        );
        assert!(
            reference.contains("override REFERENCE_MODE: bool = true;"),
            "reference_pathtrace must expose the REFERENCE_MODE override"
        );
    }
}
