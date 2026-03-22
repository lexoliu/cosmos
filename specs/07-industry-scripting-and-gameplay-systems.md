# 07. Industry, Scripting, and Gameplay Systems

## Industry foundations

The industry crate is no longer empty. It now contains the initial shared data model for:

- agriculture overlays
- logistics state
- machine state
- mechanical state
- power networks
- signal network state

These types are intentionally foundational rather than feature-complete.

## Agriculture

The current code and plan align around sparse overlays rather than inflating the base voxel structure.

Important ideas:

- crop state is tracked separately from base voxel material
- soil state is tracked separately from base voxel material
- only chunks that actually use agricultural data need the overlay structures

This keeps the main voxel representation lean while still allowing richer simulation later.

## Signals, machines, and logistics

Shared types already exist for:

- gate kinds
- sensors
- actuators
- signal behavior
- recipes
- machine input/output buffers
- belt/container/pipe/pump style logistics roles

The codebase currently provides the structural layer. The plan extends this into actual simulation, routing, and automation behavior.

## Scripting as gameplay

Scripting is a gameplay capability, not only a technical subsystem.

The current plan ties it to:

- processing hardware installed in the world
- progression through stronger compute chips
- industrial and planetary exploration pressure
- server-safe Wasmtime resource limits

## Broader gameplay loops

The overall design still centers on these loops:

- gather and refine materials
- build shelter, machines, and vehicles
- automate increasing fractions of production
- leave the starting planet to obtain higher-tier resources
- unlock stronger computation and industry systems through exploration

## Documentation stance

This spec intentionally does not classify systems as done or not done. It documents the project as a technical system made of:

- the code that already exists in the repository
- the accepted design direction currently captured in the plan

That means this document is suitable as a persistent engineering reference while the codebase continues to expand.
