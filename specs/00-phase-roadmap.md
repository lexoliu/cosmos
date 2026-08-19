# 00. Phase Roadmap

This file defines what each development phase contains: its goal, the crates it introduces or substantially extends, and the acceptance criteria that prove it is done. Spec 10's verification matrix references these phase numbers; downstream specs reference them when explaining sequencing.

The phase numbering is fixed. New work expands the most recent open phase or appends a new phase rather than renumbering earlier phases.

## Sequencing principles

- A phase is **done** when its acceptance criteria pass in CI, not when it "feels" complete.
- Phases stack: phase N assumes everything earlier is in place, never the other way round.
- Photorealism, physical accuracy, and ray tracing are not deferred to a later phase. Phase 1 already produces a path-traced reference image of a single voxel under PBR lighting; every later phase keeps that reference discipline.
- Work that is technically interesting but not on a phase's critical path is parked until the phase it serves arrives.

## Phase table

| Phase | Theme | Acceptance criteria |
|---|---|---|
| **0** | Workspace, core types, registry loading | `cargo check --workspace` succeeds. `cosmos-core` defines `WorldPos`, `ChunkCoord`, `LocalPos`, `MaterialId`, `MaterialRegistry`, `ReactionRegistry`, `Direction`. Coordinate round-trip proptest passes. Materials and reactions load from TOML with fail-fast on undefined references. |
| **1** | Pure-wgpu compute pipeline, single voxel rendered with PBR + HDR + path-traced reference | `cosmos-render` boots with wgpu 27. S64 round-trip proptest passes. `shade_basic` golden image (Cook-Torrance + AO) matches the path-traced reference within tolerance. HDR surface format negotiation works. AgX tone mapping produces a defensible image. The path-traced reference renderer is callable from CI. |
| **2** | Spherical planet, terrain generation, walking on a planet | `cosmos-planet` and `cosmos-voxel` integrate. Player spawns at `PlanetDef.spawn_point` with trees, stone, and basic ore visible. Planet generation determinism proptest passes. Atmospheric scattering renders correctly at noon and sunset. Camera-relative rendering keeps shader-space coordinates centred. |
| **3** | Simulation: thermal, fluid, granular, combustion, weather | `cosmos-simulate` integrates the EnumMap-backed `ActiveChunks` registry. Energy / volume / mass conservation tests pass. Deterministic replay matches bitwise across two runs of the same seed. Wind field gradient matches expected direction. Phase change between solid/liquid/gas conserves energy within 1e-6. Ash and CO₂ are produced by combustion. |
| **4** | Physics: rigid body, fracture, orbit, ship flight | `cosmos-physics` integrates VoxelBody with rayon-parallel mass property computation. Momentum and angular momentum conservation tests pass. UnionFind connectivity matches BFS for fracture. Kepler propagation accuracy verified against a numerical integrator. SOI patch transition is continuous. |
| **5** | Full ray-traced image: GI, SSS, atmosphere, clouds, bloom, eye adaptation | All golden image tests pass against the path-traced reference within tolerance. ReSTIR DI handles many-light scenes. ReSTIR GI converges within budget. Cloud volumetrics with multi-scattering match reference. Tone-mapping and bloom range verified. DRS settles to a stable internal resolution under load. |
| **6** | Audio: kira integration, acoustic ray tracing, dynamic reverb, ISO 9613 absorption | Through-wall muffling + underwater low-pass + vacuum silence verified. Acoustic DDA produces consistent results with the rendering DDA on the same scene. Sound-speed table matches reference values per medium. Audio budget controller holds the audio thread under its budget. |
| **7** | Scripting: dual runtime (RustPython + Wasmtime), processor WIT world, compute chips | `processor.wit` lives at `assets/wit/processor.wit` and is the single source of truth for the script API. Sandbox safety tests pass (no os, no socket, no file). Quota tests enforce per-tick fuel. API round-trip parity holds between Python and Wasm. Python autopilot example runs from `assets/scripts/examples/autopilot.py`. |
| **8** | Multiplayer: QUIC transport, snapshot-based world consumers, prediction, identity | `cosmos-net` exposes channel-based snapshots — no `Arc<RwLock<VoxelWorld>>` exists. Two players see each other in an in-process integration test. ed25519 challenge–response handshake passes. Identity export/import via mnemonic round-trips. |
| **9** | Persistence: redb tables, schema versioning, crash recovery | `cosmos-storage` writes and reads all tables. `META_TABLE.schema_version` is set on creation; loading a database with `version > current` aborts with a typed error; loading `version < current` runs the migration chain. `kill -9` recovery test succeeds: world hash after restart matches pre-crash. |
| **10** | Building tools: brush, blueprint, symmetry | Blueprint serialisation round-trips bitcode + RLE + palette indirection. Brush coverage proptest. Cross-world blueprint stamps reject unknown materials with `BlueprintLoadError::UnknownMaterial`. |
| **11** | Performance: NUMA-aware contiguous chunk pools, scheduling determinism | Spatially-ordered chunk pool replaces the naive `FxHashMap`. Load balancing metric assertions hold. No collision clipping under stress test. Deterministic scheduling proven by checksum match across thread counts. |
| **12** | Asset import: glTF voxelisation pipeline | glTF 2.0 import produces a VoxelBody with expected voxel count and material distribution. Round-trip preserves visual silhouette. |
| **12b** | Fauna: behaviour DAGs, voxel pathfinding, body-part damage | Creature spawns, perceives via S64 sight, pathfinds at chunk-graph + voxel-A* granularity, attacks. Body part destruction degrades function correctly. Spawn condition filtering matches biome / planet / time-of-day. |
| **12c** | Vegetation: L-system trees, growth, fire propagation | L-system determinism proptest. Vegetation Poisson disk spacing satisfies `min_spacing_m`. Growth stage transitions reproduce on replay. Fire spreads through canopy and structural fracture drops disconnected branches. |
| **13** | Agriculture: plant → grow → harvest, irrigation, greenhouse | Crop growth deterministic replay. Soil moisture conservation. Irrigation fluid coupling correct. Greenhouse condition satisfaction (light + temperature) verified. Catch-up after offline reload advances crops correctly. |
| **14** | Industry: signal → gate → machine → conveyor → power | Signal BFS proptest with attenuation correctness. Recipe round-trip. Power network Union-Find consistency. Logistics item conservation. Brownout proportional throttling holds. |

## Crate timeline

The dependency DAG in spec 11 already enforces direction; this table shows when each crate gets enough surface area to be useful:

| Phase | Crates introduced or substantially extended |
|---|---|
| 0 | `cosmos-core` |
| 1 | `cosmos-render`, `cosmos-test-harness` |
| 2 | `cosmos-voxel`, `cosmos-planet` |
| 3 | `cosmos-simulate` |
| 4 | `cosmos-physics` |
| 5 | `cosmos-render` (post-processing pipeline complete) |
| 6 | `cosmos-audio` |
| 7 | `cosmos-script` |
| 8 | `cosmos-net` |
| 9 | `cosmos-storage` |
| 10-14 | `cosmos-industry`, additions to `cosmos-planet` and `cosmos-simulate` |
