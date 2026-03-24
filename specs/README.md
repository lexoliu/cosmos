# Cosmos Specifications

This directory contains the technical and game-design specifications for Cosmos in Markdown.

These documents are written in English and are intended to be durable reference material for engineering, design, and future implementation. They are grounded in two sources only:

1. the current repository state
2. the active plan file

They intentionally do **not** split content into "implemented" versus "planned" sections. The goal is to describe the game and its architecture as a coherent system.

## Contents

- [01-product-vision.md](./01-product-vision.md) — design principles, player fantasy, crafting philosophy
- [02-gameplay-and-progression.md](./02-gameplay-and-progression.md) — modes, survival, tech ladder, planets, early-game loop, achievements
- [03-world-voxel-and-planet-model.md](./03-world-voxel-and-planet-model.md) — coordinates, voxel payload, materials, reactions, chunks, planets, generation
- [04-simulation-physics-and-actors.md](./04-simulation-physics-and-actors.md) — thermal, fluid, granular, combustion, weather, rigid body, orbit, actor model
- [04b-vegetation-fauna-and-player-body.md](./04b-vegetation-fauna-and-player-body.md) — player body, vegetation (L-system trees, biomes), fauna (behavior trees, voxel creatures, pathfinding)
- [05-rendering-platforms-and-performance.md](./05-rendering-platforms-and-performance.md) — S64, full compute pipeline, ReSTIR GI, atmosphere, quality, DRS, LOD, platform backends
- [06-audio-and-voice.md](./06-audio-and-voice.md) — acoustic ray tracing, reverb, medium effects, spatial voice communication
- [07-networking-storage-and-runtime.md](./07-networking-storage-and-runtime.md) — QUIC transport, persistence, server game loop, runtime decomposition, parallelism
- [08-industry-scripting-and-automation.md](./08-industry-scripting-and-automation.md) — signals, machines, logistics, power, agriculture, dual-runtime scripting (RustPython + Wasm), compute chips
- [09-ui-social-and-achievements.md](./09-ui-social-and-achievements.md) — egui UI, chat, building tools, script editor, achievement UI
- [10-testing-quality-and-tooling.md](./10-testing-quality-and-tooling.md) — unit tests, proptest, golden images, deterministic replay, CI pipeline
- [11-workspace-and-code-organization.md](./11-workspace-and-code-organization.md) — crate structure, dependency DAG, ServerMode, data-driven config, tech stack
