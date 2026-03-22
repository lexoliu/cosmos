# 09. Testing, Quality, and Tooling

## Testing philosophy

The project is intended to be tested as an engineered simulation/game system, not as a loose prototype.

The plan explicitly calls for:

- unit tests
- property tests
- deterministic replay testing
- render validation
- golden-image style visual testing
- performance tracking

## Current state in repository

The repository already includes:

- crate-local unit tests in multiple subsystems
- render shader compilation tests
- image comparison harness pieces
- render preset tests
- integration tests for industry foundations
n- storage persistence tests

## Test harness

The test harness crate currently includes:

- headless GPU setup
- JPEG rendering helpers
- preset helpers
- image diff helpers

The plan expands this toward broader deterministic and golden-image infrastructure.

## Quality direction

The project direction assumes:

- strong type-driven invariants
- zero-warning quality targets where possible
- explicit performance awareness
- deterministic simulation as a design requirement

## Documentation and specs

The `specs/` directory is now part of the project’s long-lived engineering tooling. It exists because the repository and design space are already large enough to require a durable reference separate from the implementation plan.
