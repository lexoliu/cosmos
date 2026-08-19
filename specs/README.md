# Cosmos Specifications

This directory is the **single design document** for Cosmos. It describes the target system as a coherent whole — what we are building and why — not a snapshot of what is currently implemented in the repository.

## Design north star

Cosmos targets three uncompromising properties simultaneously:

1. **Physically accurate** — voxels carry real units (metres, kelvin, pascals, joules), simulation obeys conservation laws (mass, energy, momentum, charge), and every gameplay outcome is grounded in a physical model rather than a scripted shortcut.
2. **Technically advanced** — pure compute-shader pipeline, hardware ray tracing where available with a software S64 fallback that stays competitive, ReSTIR direct + indirect illumination, physically-based atmosphere, multi-scattered volumetrics, FP16 paths, dynamic resolution scaling, hardware-aware NUMA-friendly memory layout.
3. **Photorealistic** — every shipped frame should be defensible against an offline path-traced reference of the same scene. The renderer carries a built-in path-traced reference mode whose output is the ground truth for golden-image regression.

These three properties are co-equal. A design choice that wins on one but harms another is rejected by default.

## How to read these specs

- Markdown only, English only.
- They describe the **target** design. Whether each line is currently implemented, partially implemented, or unimplemented is tracked separately in commit history and issues — not duplicated here.
- Two sources of truth feed these documents: the canonical [`CLAUDE.md`](../CLAUDE.md) project instructions and the active workspace `Cargo.toml`. When the two diverge, the spec follows `CLAUDE.md`; when a spec diverges from either, the spec is wrong and should be corrected.
- Forward-looking dependency versions are explicitly marked. The pinned versions in `Cargo.toml` are authoritative for what the code currently builds against.

## Contents

- [00-phase-roadmap.md](./00-phase-roadmap.md) — phase 0-14 milestones, crates introduced per phase, acceptance criteria
- [01-product-vision.md](./01-product-vision.md) — design principles, player fantasy, crafting philosophy, physical-realism mandate
- [02-gameplay-and-progression.md](./02-gameplay-and-progression.md) — modes, survival, tech ladder, planets, early-game loop, achievements, items, combat, vehicle controls, trade
- [03-world-voxel-and-planet-model.md](./03-world-voxel-and-planet-model.md) — coordinates, canonical voxel scale, voxel payload encoding, materials, reactions, chunks, planets, generation, biomes, caves, POIs
- [04-simulation-physics-and-actors.md](./04-simulation-physics-and-actors.md) — thermal (conduction + convection + radiation), unified fluid, granular, combustion, chemistry, weather, rigid body, orbital mechanics, actor model, deterministic seeded RNG
- [04b-vegetation-fauna-and-player-body.md](./04b-vegetation-fauna-and-player-body.md) — player body, vegetation (L-system trees, biomes, growth), fauna (behaviour DAG, voxel creatures, voxel-native pathfinding)
- [05-rendering-platforms-and-performance.md](./05-rendering-platforms-and-performance.md) — S64, full compute pipeline, ReSTIR DI + GI, path-traced reference mode, atmosphere, quality, DRS, LOD, platform backends
- [06-audio-and-voice.md](./06-audio-and-voice.md) — acoustic ray tracing, ISO 9613 atmospheric absorption, dynamic reverb, medium effects, spatial voice communication
- [07-networking-storage-and-runtime.md](./07-networking-storage-and-runtime.md) — QUIC transport, persistence, save schema versioning, channel-based world authority, server game loop, runtime decomposition, parallelism
- [08-industry-scripting-and-automation.md](./08-industry-scripting-and-automation.md) — signals, machines, logistics, power, agriculture, dual-runtime scripting (RustPython + Wasmtime), processor WIT world, compute chips
- [09-ui-social-and-achievements.md](./09-ui-social-and-achievements.md) — egui UI, chat, building tools, blueprint schema, identity & recovery, script editor, achievement UI
- [10-testing-quality-and-tooling.md](./10-testing-quality-and-tooling.md) — unit tests, proptest, golden images vs path-traced reference, deterministic replay, CI pipeline
- [11-workspace-and-code-organization.md](./11-workspace-and-code-organization.md) — crate structure, dependency DAG, ServerMode, data-driven config, tech stack with version tracking

`04b` is an explicit addendum to `04` covering player body, vegetation, and fauna — kept separate purely because section length exceeded a comfortable single-file size.
