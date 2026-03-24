# 01. Product Vision

## Premise

Cosmos is a voxel space sandbox game built around a unified voxel world, heavy simulation, programmable automation, and seamless movement from planetary surfaces to space.

The project vision is for players to:

- spawn on a starter planet
- gather resources and establish shelter
- industrialize and automate production
- build ships and leave the atmosphere
- explore new planets for new materials and capabilities
- script machines and robots using Python-first tooling backed by one gameplay capability model with RustPython and Wasmtime component runtimes
- eventually play cooperatively or competitively in multiplayer

## Core design principles

Four foundational principles govern every architectural and gameplay decision:

- **Unified voxel space**: the world uses `i64` coordinates and treats planets as dense regions within one shared spatial model. There is no scene graph, no instancing boundary, no level transition. A player flies from one planet's surface to another in the same coordinate space.
- **Compute-driven rendering**: the renderer is centered on compute shader workflows. There are no vertex/fragment shaders, no meshes, and no draw calls. Every pixel is produced by compute dispatches — ray marching, shading, post-processing, and compositing are all compute passes.
- **Data-driven behavior**: materials, reactions, crops, recipes, machines, achievements, and signal behavior are defined through shared TOML registries and tables. Adding a new material or machine is a data change, not a code change.
- **Actor-oriented scheduling**: chunk-scale work is conceptually actor-like. Each chunk carries its own active-system bitmask and is scheduled based on activity level rather than global sweeps.

## Gameplay-first design principles

All systems must serve gameplay first. The following rules override any purely technical motivation:

1. **Positive feedback every 10-30 minutes**: new tools, new materials, new abilities, new landscapes, new achievements. Avoid long stretches of pure labor.
2. **Exploration must have clear rewards**: new planets, ruins, and caves must yield unique resources, blueprints, or capabilities. No empty scenery.
3. **Building must be functional**: shelters provide insulation, pressurization, and defense. Ships provide interplanetary travel. Factories increase throughput. Buildings are never merely decorative.
4. **Automation unlocks in layers**: manual → mechanical → electrical → scripted. The growth curve must feel continuous.
5. **Multiplayer systems must generate stories**: chat, co-piloting, trade, rescue, crash landings, expeditions — systems that naturally produce social events.
6. **Complex simulation only when player-perceptible**: thermal, pressure, atmosphere, and radiation systems must translate into clear gameplay feedback. If a simulation has no visible consequence, it should not run.

## Current architecture direction

The active architecture targets **single-node vertical scaling**:

- the server aggressively exploits modern multi-core machines (96-192 cores, 1-2 TB RAM)
- simulation, physics, scripting, and IO each have dedicated thread pools
- rayon drives data-parallel workloads; tokio drives async IO; a dedicated render thread submits GPU work
- memory layout prioritizes cache locality — contiguous chunk pools, spatial ordering, NUMA awareness
- distributed execution is a future-facing research direction and is not part of the current implementation commitment

This affects scheduling, memory layout, runtime budgeting, and system decomposition throughout the project.

## Player fantasy

The intended player fantasy is not "Minecraft in space." It is a world where:

- thermodynamics, atmosphere, fluids, machinery, and logistics matter
- engineering decisions materially affect survival and expansion
- automation capability is itself a progression target — compute chips are scarce in-world resources
- more advanced computation requires exploration, mining, and infrastructure investment
- a player's factory, data center, or starship fleet is a genuine engineering achievement, not a cosmetic build

## Crafting philosophy

Cosmos does not use GUI-menu crafting. All crafting happens through world interaction:

- a furnace is built from blocks → ore and fuel are placed inside → temperature rises through thermal simulation → phase change produces molten metal → cooling yields ingots
- modular machines are assembled from component blocks (motor + piston + wheel) → the physics system automatically treats the assembly as a drivable vehicle
- a processing block + sensor + actuator + compute chip → programmable control, from simple timers to full factory automation lines

This "no magic crafting table" philosophy ensures that every production step is grounded in the simulation layer.
