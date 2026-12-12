# Cosmos

`specs/` defines the target architecture, physical models, protocols, and verification contracts; keep `specs/` synchronized with approved design changes, while `Cargo.toml` governs pinned dependency versions.

## Invariants

- One voxel edge equals one metre, and every physical quantity across storage, simulation, scripting, and shaders uses SI units; fixed-point voxel fields are accessed only through `cosmos-core` unit conversion methods.
- The universe occupies one shared `i64` voxel coordinate space rendered in camera-relative `f32` coordinates; planetary gravity, hydrostatic potential, and local vertical directions are radial relative to the dominant gravitational body, never hardcoded to a Cartesian axis.
- World generation, simulation, physics, and scripting are deterministic functions of `(seed, coord, tick, salt)` yielding identical `blake3` world checksums across thread counts, with no wall-clock timeouts or unseeded randomness in authoritative state.
- `cosmos-engine` owns `VoxelWorld` on one authoritative game thread across singleplayer, hosted, and dedicated-server modes, exchanging immutable snapshots and input commands over bounded channels without shared locks over world state or duplicated game loops.
- `cosmos-engine` and `cosmos-server` never depend on `cosmos-render`, `cosmos-audio`, or UI crates.
- All 3D scene, ray-tracing, particle, and post-processing passes execute in `wgpu` compute shaders verified against the built-in path-traced reference renderer; raster passes are restricted to the final UI overlay.
- `assets/wit/processor.wit` is the single source of truth for scripting capabilities, enforcing identical deterministic per-tick semantics and memory/step quotas in RustPython and Wasmtime without deserializing untrusted native code caches.
- Content registries in `assets/*.toml` validate cross-references and physical bounds fail-fast with typed errors and store localization keys rather than display text.
