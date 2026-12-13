//! Integration tests checking compute shader pass completeness and label uniqueness.

use cosmos_render::{ComputeShaderKind, shader};

/// Every declared pass must have real WGSL behind it.
///
/// The inventory previously listed passes whose shaders were empty
/// `@compute fn main() {}` stubs, and nothing noticed because an empty shader
/// compiles. A pass that does no work is worse than a missing one: it makes the
/// graph look finished. This asserts each source actually reads the scene or
/// writes an output rather than merely parsing.
#[test]
fn every_declared_pass_has_a_non_stub_shader() {
    for kind in ComputeShaderKind::ALL {
        let source = shader::source_for(*kind);
        let body_lines = source
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with("//"))
            .count();
        assert!(
            body_lines > 5,
            "{} is a stub: {body_lines} lines of code",
            kind.label()
        );
        assert!(
            source.contains("textureStore") || source.contains("storage, read_write"),
            "{} never writes an output, so it cannot be doing work",
            kind.label()
        );
    }
}

/// Labels are used for GPU debug markers and must stay unique.
#[test]
fn pass_labels_are_unique() {
    let mut labels = ComputeShaderKind::ALL
        .iter()
        .map(|kind| kind.label())
        .collect::<Vec<_>>();
    let declared = labels.len();
    labels.sort_unstable();
    labels.dedup();
    assert_eq!(labels.len(), declared, "duplicate pass label");
}

/// Include resolution must succeed for every pass, and leave no directive
/// behind — an unresolved `//!include` is a comment to naga, so the shader
/// would compile with the shared module silently missing.
#[test]
fn every_pass_resolves_its_includes() {
    for kind in ComputeShaderKind::ALL {
        let resolved = shader::resolved_source_for(*kind);
        assert!(
            !resolved.contains("//!include"),
            "{} still has an unresolved include after resolution",
            kind.label()
        );
    }
}
