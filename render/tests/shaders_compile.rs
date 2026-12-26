//! Every WGSL source must parse and validate.
//!
//! Shader modules are built at runtime, so before this test a typo in a
//! compute pass only surfaced as a device error after launching the game —
//! and only on the machine that had a GPU. Running naga's front end and
//! validator over the include-resolved sources catches the same errors in
//! `cargo test`, headless, on any machine.

use cosmos_render::ComputeShaderKind;
use cosmos_render::shader::{resolve_includes, source_for, sources};
use naga::valid::{Capabilities, ValidationFlags, Validator};

/// Sources that are not graph passes: the surface-format variants the
/// presenter picks between at runtime. Graph passes come from
/// [`ComputeShaderKind::ALL`] so this list cannot drift out of step with the
/// pipeline inventory the way a second hand-maintained copy did.
const PRESENT_SHADERS: &[(&str, &str)] = &[
    ("metalfx_depth.wgsl", sources::METALFX_DEPTH_WGSL),
    ("composite_rgba16f.wgsl", sources::COMPOSITE_RGBA16F_WGSL),
    ("present_bgra8.wgsl", sources::PRESENT_BGRA8_WGSL),
    ("present_rgba16f.wgsl", sources::PRESENT_RGBA16F_WGSL),
    (
        "present_upscale_bgra8.wgsl",
        sources::PRESENT_UPSCALE_BGRA8_WGSL,
    ),
    (
        "present_upscale_rgba8.wgsl",
        sources::PRESENT_UPSCALE_RGBA8_WGSL,
    ),
    (
        "present_upscale_rgba16f.wgsl",
        sources::PRESENT_UPSCALE_RGBA16F_WGSL,
    ),
    (
        "reference_pathtrace.wgsl",
        sources::REFERENCE_PATHTRACE_WGSL,
    ),
];

fn all_shaders() -> Vec<(&'static str, &'static str)> {
    ComputeShaderKind::ALL
        .iter()
        .map(|kind| (kind.label(), source_for(*kind)))
        .chain(PRESENT_SHADERS.iter().copied())
        .collect()
}

#[test]
fn every_shader_parses_and_validates() {
    for (label, source) in all_shaders() {
        let resolved = resolve_includes(source);
        let module = naga::front::wgsl::parse_str(&resolved).unwrap_or_else(|error| {
            panic!(
                "{label} failed to parse:\n{}",
                error.emit_to_string(&resolved)
            )
        });
        // Baseline WebGPU capabilities without optional `FLOAT16` (`SHADER_F16`):
        // `pack2x16float` uses `SHADER_FLOAT16_IN_FLOAT32` (core WGSL), whereas
        // `enable f16;` requires `Capabilities::FLOAT16` and must fail here.
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{label} failed validation:\n{error:?}"));
    }
}

/// The graph binds one `Params` uniform for every pass, so a pass that drifted
/// to its own copy of the struct would read the buffer with a stale layout.
#[test]
fn passes_share_the_params_struct_rather_than_redeclaring_it() {
    for (label, source) in all_shaders() {
        if !source.contains("params: Params") {
            continue;
        }
        assert!(
            source.contains("//!include \"common/types.wgsl\""),
            "{label} uses Params without including common/types.wgsl"
        );
        assert!(
            !source.contains("struct Params {"),
            "{label} declares its own Params instead of the shared one"
        );
    }
}

/// Every stochastic pass must draw its random samples from the shared 128x128x64
/// STBN 3D blue-noise texture rather than per-shader white-noise integer hashes.
#[test]
fn stochastic_passes_sample_stbn_blue_noise() {
    let stochastic = [
        ("shadow", sources::SHADOW_WGSL),
        ("restir_di", sources::RESTIR_DI_WGSL),
        ("gi", sources::GI_WGSL),
        ("reflect", sources::REFLECT_WGSL),
        ("clouds", sources::CLOUDS_WGSL),
        ("volumetric", sources::VOLUMETRIC_WGSL),
    ];
    for (label, source) in stochastic {
        assert!(
            source.contains("//!include \"common/stbn.wgsl\""),
            "{label}.wgsl must include common/stbn.wgsl"
        );
        assert!(
            !source.contains("hash3(") && !source.contains("hash2u(") && !source.contains("hash1("),
            "{label}.wgsl must not seed rays with uncorrelated white-noise integer hashes"
        );
    }
}
