# 06. Networking, Storage, and Runtime

## Networking scope

The active networking scope is authoritative multiplayer on a **single-node server**.

The network crate currently provides:

- protocol types
- packet enums
- transport channel typing
- prediction history
- endpoint scaffolding
- local scheduling/actor scaffolding

## Transport model

The project models stream classes explicitly:

- reliable ordered
- reliable unordered
- unreliable

This matches the intended split between gameplay-critical messages, chunk streaming, and latency-sensitive state such as movement or voice.

## Prediction and authority

The project direction includes:

- client prediction
- authoritative server correction
- rollback/replay style recovery
- interest management for world streaming

The codebase already contains prediction history structures and protocol surfaces for this model.

## Persistence

The storage crate now contains a real redb-backed backend.

Current capabilities include:

- chunk persistence records
- script persistence records
- chat persistence records
- coordinate key helpers
- batched chunk writes
- script/chat/event write paths
- worker-driven persistence orchestration

The plan extends this toward full world persistence, snapshots, event sourcing, and recovery flows.

## Runtime decomposition

The active plan decomposes runtime execution into:

- main game thread
- simulation thread pool
- script thread pool
- render thread
- async I/O runtime
- audio runtime

This is the core execution model that ties together networking, storage, rendering, and gameplay systems.
