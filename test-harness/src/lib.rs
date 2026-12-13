//! Deterministic replay, headless GPU, world builder, and JPEG comparison helpers for Cosmos tests.

#![forbid(unsafe_code)]

/// Deterministic world snapshots, blake3 checksums, and replay verification.
pub mod deterministic;
/// Pixel-level JPEG comparison and diff threshold assertions.
pub mod diff;
/// Headless wgpu device initialization for integration and golden-image tests.
pub mod headless_gpu;
/// Golden-frame rendering and JPEG encoding helpers.
pub mod jpeg;
/// Built-in test scene presets for headless rendering.
pub mod preset;
/// Built-in path-traced reference renderer and linear-HDR golden comparison helpers.
pub mod reference;
/// Golden-image snapshot comparison runner.
pub mod snapshot;
/// Fluent voxel world builder for deterministic test fixtures.
pub mod world_builder;
