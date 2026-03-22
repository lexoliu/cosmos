# 10. Workspace and Code Organization

## Repository shape

The root crate is the client application and the repository is a Rust workspace containing domain-specific crates.

Main domains are separated into dedicated crates for:

- core shared types
- voxel storage
- simulation
- physics
- rendering
- audio
- networking
- scripting
- storage
- planet generation
- industry
- test harness
- server executable

## Why this split matters

This organization supports:

- explicit dependency flow
- smaller compile units by subsystem
- clearer boundaries between gameplay domains
- reusable shared type definitions in `core`
- separate runtime responsibilities for client, server, and tooling

## Current crate surfaces

The codebase already reflects meaningful public surfaces in most of these crates, even when some crates are still foundational rather than feature-complete.

## Shared source of truth

Two project-wide truth sources now exist:

- the codebase
- the active plan file

The `specs/` directory is meant to bridge them into readable technical documentation.

## Documentation constraints

The user requirement for this directory is:

- Markdown only
- English only
- faithful to the repository and plan
- no invented implementation claims
- no separate completed-vs-planned split

These constraints are part of the intended maintenance model for the specs themselves.
