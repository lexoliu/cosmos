# 04. Simulation and Physics

## Simulation model

Simulation code lives in `simulate/src`.

The crate currently contains explicit passes for:

- thermal transport
- phase change
- fluid flow
- granular motion
- burning
- chemistry
- weather
- active chunk tracking

## Active chunk sets

`simulate/src/active.rs` tracks activity by subsystem.

This includes separate sets for thermal, fluid, granular, burning, signal, agriculture, logistics, and weather work.

## Thermal simulation

The current implementation includes:

- neighbor-based heat transfer
- high-temperature radiation loss
- simple convection exchanges for fluid/gas materials

The design intent in the plan remains richer than the current implementation, but the runtime surface is already shaped around chunk-based simulation passes.

## Fluid simulation

The current fluid pass includes:

- downward-first transfer
- lateral equalization
- periodic pressure/level equalization over connected regions

This matches the plan’s preference for a unified fluid model rather than separate bespoke systems.

## Granular, burning, chemistry, weather

The codebase already includes:

- falling/sliding granular swaps
- burning propagation with oxygen/pressure interaction
- reaction-table-driven chemistry application
- chunk-level weather vectors derived from temperature gradients

## Physics model

Physics code lives in `physics/src`.

Current foundations include:

- `VoxelBody`
- mass-property accumulation
- inertia tensor estimation
- simple rigid-body integration
- AABB collision helpers
- chunk connectivity fracture grouping
- basic orbit helpers such as circularization and Hohmann transfer estimates

## Planned execution model

The updated plan emphasizes single-node throughput:

- checkerboard-style spatial grouping for chunk simulation
- finer-grained per-stage pipelining
- separate script execution pool
- locality-sensitive chunk storage and scheduling
- NUMA-aware thinking for high-core-count servers
