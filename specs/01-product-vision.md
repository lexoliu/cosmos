# 01. Product Vision

## Premise

Cosmos is a voxel space-and-survival simulation built around a unified voxel world, hard physical realism, programmable automation, and seamless travel from planetary surfaces to space. Every system — thermal, fluid, structural, atmospheric, electromagnetic, gravitational, acoustic, optical — is grounded in real units and conservation laws.

## Design north star

Three properties are co-equal and uncompromising:

1. **Physically accurate.** A voxel is one cubic metre. Temperature is in kelvin, pressure in pascals, energy in joules, mass in kilograms. Heat flows by conduction, convection, and radiation. Fluids conserve volume. Rigid bodies conserve momentum and angular momentum. Orbits follow Kepler. A flame extinguishes in vacuum because the simulation actually tracks oxygen concentration.
2. **Technically advanced.** Pure compute-shader pipeline; hardware ray tracing where available with a software S64 fallback that stays competitive; ReSTIR direct + indirect illumination; physically-based atmosphere (Bruneton/Hillaire); multi-scattered volumetric clouds; FP16 paths; dynamic resolution scaling; hardware-aware NUMA-friendly memory layout; channel-based actor authority instead of global locks.
3. **Photorealistic.** A built-in path-traced reference mode renders the same scene without temporal accumulation or upscaling; its output is the ground truth that every shipped frame is compared against in CI. Visible deviation from the reference is a bug.

A design choice that wins on one but harms another is rejected by default.

## Player fantasy

The player fantasy is **not** "Minecraft in space." It is:

- thermodynamics, atmosphere, fluids, machinery, and logistics matter
- engineering decisions materially affect survival and expansion
- automation capability is itself a progression target — compute chips are scarce in-world resources gated by exploration
- a player's factory, data centre, or starship fleet is a genuine engineering achievement, not a cosmetic build
- the world looks like a photograph because the renderer is solving the same equations a photograph does

## Core architectural principles

Four principles govern every architectural and gameplay decision:

- **Unified voxel space.** The world uses `i64` coordinates, treats planets as dense regions within one shared spatial model, and renders via camera-relative `f32` for shader-side precision. There is no scene graph, no instancing boundary, no level transition. A player flies from one planet's surface to another in the same coordinate space.
- **Compute-driven rendering.** The renderer is centred on compute shader workflows. There are no vertex/fragment shaders, no meshes, and no draw calls. Every pixel is produced by compute dispatches — ray marching, shading, post-processing, and compositing are all compute passes.
- **Data-driven behaviour.** Materials, reactions, crops, recipes, machines, achievements, biomes, creatures, and signal behaviour are defined through shared TOML registries and tables. Adding a new material or machine is a data change, not a code change.
- **Channel-based actor scheduling.** Chunk-scale work is actor-like. Each chunk carries its own active-system bitmask, is owned by a single thread for write operations, and exchanges state with consumers (render, audio, script, network) through typed channels — never through shared `Mutex` or `RwLock` over world state.

## Gameplay-first design principles

All systems must serve gameplay first. The following rules override any purely technical motivation:

1. **Positive feedback every 10-30 minutes.** New tools, new materials, new abilities, new landscapes, new achievements. Avoid long stretches of pure labour.
2. **Exploration must have clear rewards.** New planets, ruins, and caves must yield unique resources, blueprints, or capabilities. No empty scenery.
3. **Building must be functional.** Shelters provide insulation, pressurisation, and defence. Ships provide interplanetary travel. Factories increase throughput. Buildings are never merely decorative.
4. **Automation unlocks in layers.** Manual → mechanical → electrical → scripted. The growth curve must feel continuous.
5. **Multiplayer systems must generate stories.** Chat, co-piloting, trade, rescue, crash landings, expeditions — systems that naturally produce social events.
6. **Complex simulation only when player-perceptible.** Thermal, pressure, atmosphere, and radiation systems must translate into clear gameplay feedback. If a simulation has no visible consequence, it does not run that frame.

## Current architecture direction

The active architecture targets **single-node vertical scaling** with a graceful degradation path for commodity hardware:

- on a high-end host (32-128 cores, 128 GB+ RAM), simulation, physics, scripting, and IO each get dedicated thread pools and aggressive parallelism
- on a commodity host (8-16 cores, 32 GB), the same scheduler reduces concurrent active-chunk count rather than disabling features
- rayon drives data-parallel workloads; tokio drives async IO; a dedicated render thread submits GPU work
- memory layout prioritises cache locality — contiguous chunk pools, spatial ordering (Hilbert/Morton as memory-layout strategy, not as distributed-partition strategy), NUMA awareness when the platform exposes it
- distributed multi-node execution is a deferred future direction, not a current commitment

The minimum host profile that must remain playable at the lowest internal resolution is documented in spec 05.

## Crafting philosophy

Cosmos does not use GUI-menu crafting. All crafting happens through world interaction:

- a furnace is built from blocks → ore and fuel are placed inside → temperature rises through thermal simulation → phase change produces molten metal → cooling yields ingots
- modular machines are assembled from component blocks (motor + piston + wheel) → the physics system automatically treats the assembly as a drivable vehicle
- a processing block + sensor + actuator + compute chip → programmable control, from simple timers to full factory automation lines

This "no magic crafting table" philosophy ensures that every production step is grounded in the simulation layer.

## Long-term AI inference

The design reserves a far-future path for AI inference inside the game's scripting environment. That is not a current implementation goal. The architecture leaves space for inference backends behind the same trait surface used by upscalers and denoisers, but assumes nothing about them.
