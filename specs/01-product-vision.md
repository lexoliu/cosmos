# 01. Product Vision

## Premise

Cosmos is a voxel space sandbox game built around a unified voxel world, heavy simulation, programmable automation, and seamless movement from planetary surfaces to space.

The project vision is for players to:

- spawn on a starter planet
- gather resources and establish shelter
- industrialize and automate production
- build ships and leave the atmosphere
- explore new planets for new materials and capabilities
- script machines and robots using Python-facing tooling backed by Wasmtime
- eventually play cooperatively or competitively in multiplayer

## Core design principles

The plan defines four foundational principles:

- **Unified voxel space**: the world uses large integer coordinates and treats planets as dense regions within one shared spatial model
- **Compute-driven rendering**: the renderer is centered on compute workflows rather than mesh-first draw-call pipelines
- **Data-driven behavior**: materials, reactions, crops, recipes, and signal behavior are defined through shared registries and tables
- **Actor-oriented scheduling**: chunk-scale work is conceptually actor-like and scheduled by activity

## Current architecture direction

The active architecture direction is now explicit:

- the mainline target is **single-node vertical scaling**
- the server should aggressively exploit modern multi-core machines
- distributed execution is future-facing and not part of the current implementation commitment

This affects scheduling, memory layout, runtime budgeting, and system decomposition throughout the project.

## Player fantasy

The intended player fantasy is not just "Minecraft in space." It is a world where:

- thermodynamics, atmosphere, fluids, machinery, and logistics matter
- engineering decisions materially affect survival and expansion
- automation capability is itself a progression target
- more advanced computation is a scarce, in-world resource
