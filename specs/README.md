# Cosmos Specifications

This directory is the **single design document** for Cosmos. It describes the target system as a coherent whole — what we are building and why — not a snapshot of what is currently implemented in the repository.

## Design north star

Cosmos targets three uncompromising properties simultaneously:

1. **Physically accurate** — voxels carry real units (metres, kelvin, pascals, joules), simulation obeys conservation laws (mass, energy, momentum, charge), and every gameplay outcome is grounded in a physical model rather than a scripted shortcut.
2. **Technically advanced** — pure compute-shader pipeline, hardware ray tracing where available with a software S64 fallback that stays competitive, ReSTIR direct + indirect illumination, physically-based atmosphere, multi-scattered volumetrics, FP16 paths, dynamic resolution scaling, hardware-aware NUMA-friendly memory layout.
3. **Photorealistic** — every shipped frame is defensible against an offline path-traced reference of the same scene. The renderer carries a built-in path-traced reference mode whose pre-tonemap linear HDR radiance output is the ground truth for lighting, reflection, volumetric, and atmospheric regression tests.

These three properties are co-equal. A design choice that wins on one but harms another is rejected by default.

## How to read these specs

- Markdown only, English only.
- They describe the **target** design. Implementation status and delivery sequencing live in GitHub issues using native sub-issue and blocking relations — never as phase numbers or status checklists inside `specs/`.
- Two sources of truth feed these documents: the repository [`AGENTS.md`](../AGENTS.md) invariants and the active workspace `Cargo.toml`. When dependency versions diverge, `Cargo.toml` is authoritative for what the workspace currently builds against; forward-looking dependencies are explicitly marked `(target)`.

## Contents

- [01-product-vision.md](./01-product-vision.md) — design principles, player fantasy, crafting philosophy, physical-realism mandate
- [02-gameplay-and-progression.md](./02-gameplay-and-progression.md) — modes, survival, tech ladder, planets, early-game loop, achievements, items, combat, vehicle controls, trade
- [03-world-voxel-and-planet-model.md](./03-world-voxel-and-planet-model.md) — coordinates, canonical voxel scale, SI fixed-point voxel payload, materials, reactions, chunks, spherical planets, radial generation, biomes, caves, POIs
- [04-simulation-physics-and-actors.md](./04-simulation-physics-and-actors.md) — 3D thermal (conduction + radial convection + radiation), enthalpy-conserving phase change, radial fluid & ideal gas, granular, combustion, chemistry, authoritative CPU weather, rigid body, orbital mechanics, actor scheduling, deterministic seeded RNG
- [04b-vegetation-fauna-and-player-body.md](./04b-vegetation-fauna-and-player-body.md) — spherical radial player body, cross-chunk radial vegetation (L-system trees, biomes, growth), multi-voxel fauna (behaviour DAG, voxel pathfinding)
- [05-rendering-platforms-and-performance.md](./05-rendering-platforms-and-performance.md) — `32³` hybrid S64 hierarchy & 4 km shaded LOD, full compute world/particle/post pipeline, ReSTIR DI + GI, path-traced reference mode, Bruneton atmosphere, water refraction, zero-allocation DRS, platform backends
- [06-audio-and-voice.md](./06-audio-and-voice.md) — client-side Kira mixer, S64 acoustic ray tracing, ISO 9613 atmospheric absorption, flood-fill Sabine reverb, pressure-gated medium effects, QUIC Datagram spatial voice
- [07-networking-storage-and-runtime.md](./07-networking-storage-and-runtime.md) — `cosmos-engine` single-thread world authority, QUIC multi-stream + Datagram transport, `redb` schema migrations, 32-byte pubkey keys, RLE+`zstd` persistence, crash recovery
- [08-industry-scripting-and-automation.md](./08-industry-scripting-and-automation.md) — 16-channel signals, machines, logistics, brownout power grids, greenhouse agriculture, deterministic per-tick dual-runtime scripting (RustPython + Wasmtime), processor WIT world, compute chips
- [09-ui-social-and-achievements.md](./09-ui-social-and-achievements.md) — `egui-wgpu` UI overlay, runtime `FxHashMap` localization, chat, `.cosmosbp` blueprints, full-pubkey auth & BIP-39 identity recovery, script editor, achievement UI
- [10-testing-quality-and-tooling.md](./10-testing-quality-and-tooling.md) — unit tests, proptest, linear-HDR golden regression vs path-traced reference, cross-thread `blake3` deterministic replay, unified CI pipeline
- [11-workspace-and-code-organization.md](./11-workspace-and-code-organization.md) — 16-crate structure (`cosmos-engine`), dependency DAG, `ServerMode`, data-driven TOML registries, tech stack

`04b` is an explicit addendum to `04` covering player body, vegetation, and fauna — kept separate purely because section length exceeded a comfortable single-file size.
