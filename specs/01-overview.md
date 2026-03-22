# 01. Overview

## Project goal

Cosmos is a voxel space sandbox with a unified world coordinate system, compute-driven rendering, simulation-heavy gameplay, programmable automation, and an eventual multiplayer server model.

The current design direction is to prioritize a **single-machine, heavily multithreaded server**. Distributed execution is explicitly deferred to future research.

## Product pillars

- Unified voxel space with large world coordinates.
- Compute-shader-first rendering.
- Data-driven materials and reactions.
- Actor-style chunk scheduling within a single process.
- Automation and scripting as core gameplay, not just convenience features.

## Design stance

The codebase and plan currently favor these constraints:

- Cross-platform baseline paths must remain available.
- Platform-specific acceleration should be additive and isolated behind interfaces.
- Single-node vertical scaling is the mainline strategy.
- Gameplay systems should justify technical complexity.

## Planned long-term themes

- More advanced rendering backends per platform.
- Richer industry and agriculture systems.
- In-game scripting gated by hardware-like compute chips.
- Multiplayer authority, persistence, and world streaming.
- Future distributed execution only after single-machine scaling is exhausted.
