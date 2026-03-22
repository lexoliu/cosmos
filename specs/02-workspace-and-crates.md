# 02. Workspace and Crates

## Workspace structure

The repository is a Rust workspace rooted at `Cargo.toml`. The root package is also the client application.

Workspace members:

- `core` — shared coordinate, voxel, material, reaction, crop, recipe, and signal types
- `voxel` — chunk storage and voxel world indexing
- `simulate` — world simulation passes
- `physics` — rigid-body and orbit primitives
- `render` — rendering context, presenter, shader registry, and render configuration
- `audio` — voice/audio configuration surface
- `net` — protocol, transport typing, prediction, scheduler, and endpoint scaffolding
- `script` — Wasmtime-facing runtime and validation surface
- `storage` — redb-backed persistence layer
- `planet` — planet definitions and deterministic chunk generation
- `industry` — agriculture, signal, machine, logistics, and power foundations
- `test-harness` — headless GPU and image-based testing helpers
- `server` — server entry point crate

## Dependency philosophy

The workspace uses shared versions through `[workspace.dependencies]`.

Important examples already reflected in the codebase:

- `wgpu`, `winit` for rendering/windowing
- `rayon` for CPU parallelism
- `tokio` for async I/O and server/runtime orchestration
- `redb` for persistence
- `quinn` for QUIC transport
- `wasmtime` for script execution and validation
- `smallvec`, `rustc-hash`, `petgraph` for performance-sensitive structures

## Mainline architecture assumption

The active plan now assumes:

- one server process per world
- aggressive multithreading and vertical scaling
- platform optimizations layered behind traits or capability detection
- distributed systems not in the near-term implementation path
