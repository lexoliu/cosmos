# 04. Simulation, Physics, and Actors

## Simulation systems

The simulation crate is structured around explicit subsystem passes:

- thermal
- phase change
- fluid
- granular
- burning
- chemistry
- weather
- active chunk tracking

The current repository already contains concrete implementations for these subsystems, even though the long-term design remains broader than the current code.

## Simulation scheduling direction

The updated plan emphasizes **single-machine throughput** over distributed complexity.

Key scheduling ideas are:

- spatial grouping such as checkerboard partitioning
- rayon-driven parallel work inside safe chunk groups
- fine-grained progression between simulation stages
- locality-aware scheduling and storage

Rather than distributing chunks across machines, the active strategy is to maximize cache locality and multi-core efficiency on high-core-count servers.

## Physics systems

The physics crate currently includes:

- mass-property accumulation
- inertia tensor estimation
- rigid-body integration
- simple AABB collision helpers
- chunk connectivity fracture grouping
- orbit helpers

The plan treats ship construction and voxel body fracture as core gameplay, so rigid-body and structural logic are not optional add-ons.

## Actor model

Chunk actors remain part of the architecture, but the active interpretation is now local rather than distributed.

Important direction:

- actor-like ownership and scheduling still matter
- mailboxes are expected to be process-local channels
- direct shared-memory reads are preferred for hot neighbor access
- actor messaging is for coordination, invalidation, and scheduling rather than remote node communication

## Memory locality and NUMA

The revised plan explicitly prioritizes memory locality because modern servers provide a very high vertical-scaling ceiling.

The project therefore intends to emphasize:

- contiguous chunk pools rather than scattered heap objects
- spatial ordering of chunks in memory
- NUMA-aware scheduling on large multi-socket or high-core-count systems

This is treated as a more valuable near-term optimization target than distributed scheduling.
