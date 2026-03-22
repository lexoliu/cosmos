# 05. Rendering and Platform Strategy

## Rendering baseline

The render crate provides the current rendering foundation:

- surface/context setup
- compute presenter
- shader registry
- compute pipeline inventory
- dynamic quality configuration
- S64 builder and chunk upload bookkeeping

The current baseline remains **pure wgpu** and compute-centric.

## Shader inventory

The render pipeline is organized around named compute passes and shader source registration.

The codebase currently exposes:

- a `ComputeShaderKind` enum
- phase-specific and global pipeline inventories
- shader sources registered through a compile-time macro plus `const` bindings
- integration tests that compile every registered shader module

## Quality and scaling

`render/src/quality.rs` currently models:

- `QualityPreset`
- `RenderScale`
- `DynamicResolutionController`

The plan extends this into a broader render-graph policy surface including GI, denoising, reflections, volumetrics, and upscaling choices.

## Platform capability layer

The repository now includes a render platform capability abstraction in `render/src/platform.rs`.

It captures the current intended backend selection model for:

- buffer upload path
- ray tracing backend
- upscaler backend
- denoiser backend
- frame interpolation backend
- inference backend

This does not implement every optimized backend yet, but it gives the documentation and code a common capability vocabulary.

## UMA and zero-copy uploads

The active design explicitly takes advantage of pure-wgpu platform capabilities where possible.

A key example is unified memory upload optimization:

- if `MAPPABLE_PRIMARY_BUFFERS` is available, chunk/S64 upload paths can prefer shared mappable primary buffers
- on such platforms, CPU-generated data can be written directly to GPU-visible storage buffers
- otherwise the path falls back to staging plus `queue.write_buffer()`

This is especially relevant on Apple Silicon but is intentionally described as a capability-based optimization, not a hardcoded platform check.

## Ray tracing abstraction

The render plan uses a `RayTracer` abstraction.

Current documented backends are:

- `S64ComputeRayTracer` — pure wgpu baseline
- `WgpuRayQueryTracer` — future optional path where backend support matures
- `MetalIntersectorTracer` — Apple-specific native Metal path

## Apple-specific ray tracing plan

Apple platforms are intended to use native Metal ray tracing rather than waiting on wgpu’s Metal ray-query maturity.

The plan states:

- Apple uses a `MetalIntersectorTracer`
- it accesses Metal through `wgpu::hal` for this path
- M3 / A17 Pro and later gain hardware acceleration transparently
- earlier Apple Silicon falls back to Metal’s software path transparently

For voxel content, the preferred design is **hybrid traversal**:

- coarse S64 levels are represented as AABBs in a Metal acceleration structure
- Metal handles coarse intersection
- fine voxel traversal remains S64/DDA-driven in compute

This avoids per-voxel acceleration-structure explosion while still using native RT acceleration effectively.

## Upscaling, denoising, interpolation, inference

The current plan treats platform optimizations as pluggable traits rather than branches scattered across the render graph.

Documented interface families include:

- `TemporalUpscaler`
- `Denoiser`
- `FrameInterpolator`
- `InferenceEngine`

The baseline path remains all-wgpu.

Apple, NVIDIA, DirectSR, and future inference backends are layered later by feature flag and platform module boundaries.

## AI inference note

A future in-game Python AI inference feature is part of the long-term design direction, but it is explicitly far-future and not part of the current mainline implementation.
