# 07. Industry, Scripting, and Automation

## Industry model

The industry design is a major part of the game identity.

It is not treated as optional late-game flavor. It is one of the central progression systems.

The current repository already includes foundational types for:

- agriculture overlays
- logistics state
- machine state
- mechanical state
- power networks
- signal network state

## Agriculture

The active design uses sparse overlays rather than extending every voxel with agricultural state.

This allows:

- crop stage progression
- soil moisture and nutrient tracking
- irrigation and greenhouse logic
- automation over fields without bloating the base voxel representation

## Signal and redstone-like logic

The plan defines a signal system with:

- wires
- sources
- gates
- sensors
- actuators
- timers
- channels/colors

The repository already includes shared signal enums and industry state scaffolding that will grow into the full engineering system.

## Machines and logistics

The planned industry stack includes:

- conveyors and routing
- containers and hoppers
- pipes and pumps
- recipe-driven machines
- power distribution
- programmable control

The current codebase provides the first structural layer of these systems.

## Scripting model

The scripting system is based on:

- Wasmtime for execution
- Waspy as the Python-facing compilation front-end
- WIT-defined game APIs
- server-side validation and quota enforcement

The codebase already includes:

- source/module types
- processor runtime indexing
- validator surface
- quota definitions

## Compute chips and data centers

A key design addition in the active plan is that script execution depends on in-world compute hardware.

That means:

- scripts run only on processors equipped with compute chips
- stronger chips mean higher Wasmtime budgets
- stronger chips require progression and exploration
- large automation systems naturally become infrastructure projects
- data-center-like builds become meaningful gameplay objects

This turns compute into both a progression resource and a server-cost control lever.

## Future AI inference

The long-term design leaves room for AI inference inside the scripting ecosystem.

This is explicitly a far-future direction. The current spec only records that the architecture is intended to leave space for inference backends rather than assuming the feature exists now.
