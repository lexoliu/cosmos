# 05. Rendering, Platforms, and Performance

## Rendering philosophy

The project is built around a compute-first rendering stack.

The repository currently includes:

- a GPU context and surface setup path
- a compute presenter
- shader source registration
- a compute pipeline inventory
- dynamic quality settings
- a platform capability layer
- an S64 builder and chunk upload bookkeeping

## S64 and chunk upload

The long-term rendering model uses S64-style hierarchical voxel acceleration structures.

The current code already has S64-related structures and chunk upload bookkeeping. The plan continues to treat S64 as the baseline representation for ray traversal.

## UMA-aware upload strategy

The plan now explicitly includes a pure-wgpu platform optimization path for unified memory systems.

Desired behavior:

- if `MAPPABLE_PRIMARY_BUFFERS` is supported, use shared mappable storage buffers for S64 uploads
- rebuild chunk data on CPU
- write directly into GPU-visible storage memory
- let GPU ray passes read from that shared buffer directly
- otherwise fall back to staging plus `queue.write_buffer()`

This is particularly relevant for Apple Silicon, but it is expressed as a capability path, not a hardcoded Apple-only rule.

## Platform capability layer

The repository now includes `render/src/platform.rs` with a capability vocabulary for:

- upload path
- ray tracing backend
- upscaler backend
- denoiser backend
- frame interpolation backend
- inference backend

This is the intended place to encode platform selection policy without scattering platform checks through the render graph.

## Ray tracing strategy

The active design uses a `RayTracer` abstraction.

Documented backends are:

- `S64ComputeRayTracer`
- `WgpuRayQueryTracer`
- `MetalIntersectorTracer`

### Apple platforms

Apple platforms are expected to prefer native Metal ray tracing rather than waiting for wgpu’s experimental Metal RT path to be production-ready.

The plan states:

- Metal is accessed through a lower-level path for Apple-native ray tracing work
- `MTLIntersector` is the intended intersection API
- newer Apple chips gain hardware acceleration transparently
- older Apple Silicon falls back transparently through Metal’s own implementation strategy

### Hybrid voxel traversal

Because the world is voxel-based rather than triangle-based, the plan does **not** assume a one-AABB-per-voxel acceleration structure.

Instead, the intended Apple path is hybrid:

- coarse S64 hierarchy exported as AABB-like acceleration nodes
- Metal handles coarse intersection
- compute/DDA handles the fine voxel step

That keeps voxel traversal practical while still exploiting Apple-native RT acceleration.

## Upscaling and denoising

The render plan uses abstract interfaces for:

- temporal upscaling
- denoising
- frame interpolation
- inference

The baseline path remains all-wgpu.

Platform-specific examples in the plan include:

- MetalFX on Apple platforms
- DLSS on NVIDIA platforms
- DirectSR on supported Windows paths
- FSR-style compute fallback

## FP16 and platform acceleration

The plan also calls out broader platform opportunities:

- WGSL `f16` via `SHADER_F16`
- platform-native denoise/upscale/frame-generation backends
- memoryless/tile-optimized render targets where backend support allows
- long-term inference backends such as Core ML / ANE or other specialized engines

## Performance stance

The current performance strategy is layered:

1. a fully portable wgpu baseline
2. capability-based pure-wgpu optimizations like UMA and FP16
3. optional backend/platform integration modules behind traits and feature gates
