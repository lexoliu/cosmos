# 03. World, Voxel, and Planet Model

## Coordinate model

The codebase defines:

- `WorldPos`
- `ChunkCoord`
- `LocalPos`

Chunks are `32 x 32 x 32` voxels.

This coordinate model already exists in `core/src/coord.rs` and is the shared foundation for world logic, rendering, storage keys, and simulation.

## Voxel payload

A voxel carries:

- material id
- fluid type
- fluid level
- temperature
- pressure

This is intentionally compact and generic enough to support thermal, fluid, atmospheric, and industrial systems.

## Material system

The material model in `core/src/material.rs` already expresses:

- density
- phase-at-room-temperature
- melting and boiling points
- ignition behavior
- thermal properties
- mechanical properties
- acoustic properties
- optical properties
- granular behavior
- signal behavior
- soil/farmland tags

This is the central shared data vocabulary for the rest of the game.

## Reactions

The codebase includes a material reaction registry keyed by material pair and temperature threshold.

The plan treats reaction logic as part of the simulation stack, not just a crafting table.

## Chunk storage

The current chunk representation stores material densely and extension data lazily.

This design supports:

- dense random access
- optional extension allocation
- fast per-voxel reads and writes
- uniform chunk detection

## World indexing

The current voxel world uses `FxHashMap<ChunkCoord, ChunkData>` plus dirty tracking.

The active plan now treats this as an acceptable current representation but pushes toward a more locality-aware storage model for server-scale execution, such as:

- contiguous pools
- slab or vector-backed storage
- spatially ordered layout
- separate index tables for lookup

## Planets

Planets are currently modeled as deterministic definitions plus chunk generation.

The intended world model is still a **single shared voxel space**. A planet is not a special scene type; it is a region with particular density, terrain, atmosphere, ocean, and resource parameters.

## Planet generation

The current `planet` crate already includes:

- `PlanetDef`
- `PlanetRegistry`
- deterministic chunk generation based on noise and planet parameters

The plan extends this toward richer biomes, weather coupling, atmosphere, POIs, and exploration rewards.
