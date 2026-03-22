# 03. World and Voxel Model

## Coordinates

Core coordinate types live in `core/src/coord.rs`.

- `WorldPos { x: i64, y: i64, z: i64 }`
- `ChunkCoord { x: i32, y: i32, z: i32 }`
- `LocalPos { x: u8, y: u8, z: u8 }`

Chunk size is fixed at `32^3` voxels.

The API supports:

- world-to-chunk/local conversion
- chunk/local-to-world conversion
- stable linear indexing inside a chunk

## Voxel representation

Core voxel data lives in `core/src/voxel.rs`.

A voxel contains:

- `material`
- `fluid_type`
- `fluid_level`
- `temperature`
- `pressure`

`Voxel::VACUUM` is the canonical empty/default state.

## Materials, reactions, crops, recipes, and signals

Shared game-system definitions are in `core`:

- `material.rs`
- `reaction.rs`
- `crop.rs`
- `recipe.rs`
- `signal.rs`

The codebase already exposes:

- material physical and optical properties
- reaction lookup by material pair and temperature
- crop and stage definitions
- recipe definitions and slots
- signal behavior and industry-related enums

These shared types are used to keep simulation, industry, and scripting on a common vocabulary.

## Chunk storage

Chunk storage is implemented in `voxel/src/chunk.rs`.

Key design points:

- dense material storage in a boxed array
- optional extension storage for fluid, temperature, and pressure
- default-state elision for extension data
- direct `get` and `set` by `LocalPos`
- uniform-chunk detection

## Voxel world

`voxel/src/world.rs` provides a chunk-indexed world map.

Current structure:

- chunk map keyed by `ChunkCoord`
- dirty-chunk tracking
- world-position voxel access
- chunk creation and insertion helpers

The current code uses `FxHashMap<ChunkCoord, ChunkData>`.

The active plan intends to evolve this toward a more locality-friendly pool/index design for server-scale execution, but the shared abstraction remains chunk-addressed world access.

## Planet generation

The planet crate defines `PlanetDef` and deterministic chunk generation.

Current code and plan align on these ideas:

- planets are just dense regions inside the unified voxel space
- chunk generation is deterministic from planet parameters and noise
- spawn prewarm is centered around a configured spawn point
