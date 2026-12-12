# 11. Workspace and Code Organisation

## Repository shape

The root crate is the client application. The repository is a Rust workspace containing domain-specific library crates plus two binary targets (client and server).

```
cosmos/
├── AGENTS.md               # repository architectural invariants
├── CLAUDE.md               # symlink -> AGENTS.md
├── Cargo.toml              # workspace root AND client crate [package]
├── src/                    # client presentation, prediction & UI shell (src/main.rs)
├── core/                   # cosmos-core
├── voxel/                  # cosmos-voxel
├── simulate/               # cosmos-simulate
├── physics/                # cosmos-physics
├── planet/                 # cosmos-planet
├── industry/               # cosmos-industry
├── script/                 # cosmos-script
├── storage/                # cosmos-storage
├── net/                    # cosmos-net
├── engine/                 # cosmos-engine — single-thread authoritative headless world runtime
├── render/                 # cosmos-render (client-only)
├── audio/                  # cosmos-audio (client-only)
├── asset-macros/           # cosmos-asset-macros — proc-macro compile-time asset validation/embedding
├── compiled-assets/        # cosmos-compiled-assets — precompiled registry/asset tables
├── test-harness/           # cosmos-test-harness (dev-dependency)
├── server/                 # thin headless dedicated server binary wrapping cosmos-engine + cosmos-net
├── assets/
│   ├── achievements.toml
│   ├── behavior_trees.toml
│   ├── biomes.toml
│   ├── creatures.toml
│   ├── crops.toml
│   ├── i18n/
│   ├── items.toml
│   ├── machines.toml
│   ├── materials.toml
│   ├── planets.toml
│   ├── pois.toml
│   ├── reactions.toml
│   ├── recipes.toml
│   ├── scripts/
│   │   ├── default_processor.py
│   │   ├── benchmark_processor.py
│   │   ├── default_processor.wat
│   │   ├── benchmark_processor.wat
│   │   └── examples/
│   │       └── autopilot.py
│   ├── vegetation.toml
│   ├── wit/
│   │   └── processor.wit
│   ├── triangle_test.gltf
│   └── shaders/
│       ├── common/
│       │   ├── noise.wgsl
│       │   ├── dda.wgsl
│       │   ├── math.wgsl
│       │   ├── brdf.wgsl
│       │   └── importance_sample.wgsl
│       ├── raymarch.wgsl
│       ├── shade.wgsl
│       ├── shadow.wgsl
│       ├── gi.wgsl
│       ├── denoise.wgsl
│       ├── reflect.wgsl
│       ├── atmosphere.wgsl
│       ├── atmosphere_lut.wgsl
│       ├── aerial_perspective.wgsl
│       ├── water.wgsl
│       ├── procedural_tex.wgsl
│       ├── volumetric.wgsl
│       ├── clouds.wgsl
│       ├── sss.wgsl
│       ├── bloom.wgsl
│       ├── exposure.wgsl
│       ├── upscale.wgsl
│       ├── composite.wgsl
│       ├── compute_stub.wgsl
│       ├── triangle.wgsl
│       ├── present_bgra8.wgsl
│       ├── present_rgba16f.wgsl
│       ├── present_upscale_bgra8.wgsl
│       └── present_upscale_rgba16f.wgsl
├── tests/
│   ├── golden/
│   ├── render/
│   ├── simulation/
│   ├── physics/
│   ├── network/
│   └── industry/
├── benches/
└── specs/                  # this documentation directory
```

## Client binary embeds `cosmos-engine`

The root crate (`cosmos`) is the **client binary**. It embeds `cosmos-render`, `cosmos-audio`, `egui`, `cosmos-net`, and `cosmos-engine`, enabling all three runtime modes without duplicating world authority (see spec 07):

```rust
pub enum ServerMode {
    Singleplayer { engine: EngineHandle },
    Host         { engine: EngineHandle, listener: quinn::Endpoint },
    Client       { endpoint: quinn::Endpoint },
}
```

There is no shared `Arc<RwLock<VoxelWorld>>` or `Arc<Mutex<VoxelWorld>>` anywhere. `cosmos-engine` owns the world on its authoritative game thread; the local client is one of its bounded-channel snapshot consumers.

## Dedicated server binary

The `server/` crate is a thin **headless dedicated server** binary wrapping `cosmos-engine`, `cosmos-net`, and `cosmos-storage`. It never depends on `cosmos-render`, `cosmos-audio`, or `egui`, producing a lean cloud-deployable binary that executes the exact same authoritative `cosmos-engine` tick as singleplayer and hosted games.

## Crate responsibility summary

| Crate | Purpose |
|---|---|
| `cosmos-core` | SI coordinates, fixed-point `Voxel` accessors, materials, reactions, crops, recipes, signals, directions, creature/vegetation/POI types, behaviour DAG traits, item/equipment types, seeded `SimSalt` RNG. Depended on by every other crate. |
| `cosmos-voxel` | `ChunkData`, `ChunkExtData`, sparse `ChunkBlockEntities`, `ChunkPool` recycling, 512-bit render dirty masks, `VoxelWorld` |
| `cosmos-planet` | `PlanetDef`, `PlanetRegistry`, 3D radial spherical terrain/ocean/atmosphere generation, `domain_warp_3d` caves, cross-chunk radial L-system vegetation, BSP ruins & orbital wrecks |
| `cosmos-simulate` | `EnumMap`-backed `ActiveChunks`, 3D substepped thermal conduction/convection/radiation, enthalpy-conserving phase change, radial fluid & ideal-gas solver, two-stage granular, combustion/chemistry, authoritative CPU weather, sapling growth & fauna simulation |
| `cosmos-physics` | `VoxelBody`, cube self-inertia + parallel-axis mass properties, spherical SOI gravity, gyroscopic rotational integration, rotated OBB/voxel collision, 6-connected voxel `UnionFind` fracture, radial buoyancy/drag, Kepler orbit propagation & SOI patching |
| `cosmos-industry` | 16-channel signal BFS, `UnionFind` brownout power grids, belt/sorter/hopper/pipe logistics, recipe machines, mechanical `VoxelBody` joints, greenhouse agriculture overlays & offline catch-up |
| `cosmos-script` | Canonical `processor.wit` host capabilities, deterministic step-counted RustPython & fuel/limiter-bounded Wasmtime component runtimes, `ComputeChip` priority budgets & circuit-breaker |
| `cosmos-storage` | `redb` persistence, `META_TABLE` schema migrations, 32-byte pubkey player keys, monotonic chat/event sequences, RLE+`zstd` chunk records, async `spawn_blocking` worker & WAL crash recovery |
| `cosmos-net` | QUIC transport (`quinn`: Stream 0 control, per-chunk unidirectional streams, RFC 9221 Datagrams), bounded frame decoders, Ed25519 challenge-response handshake, 60 Hz `PredictionHistory` |
| `cosmos-engine` | Single-thread 20 Hz authoritative world runtime orchestrating `voxel`, `planet`, `simulate`, `physics`, `industry`, `script`, and `storage`, emitting immutable CoW `RenderSnapshot` / `AudioSnapshot` / `OutboundNetBatch` channels |
| `cosmos-render` | Client-only `wgpu` compute pipeline, `32³` hybrid S64 GPU arena & 4 km shaded LOD, ReSTIR DI/GI, temporal-spatial denoiser, Bruneton LUTs, clouds, water refraction, tile-binned compute particles, path-traced reference renderer, zero-allocation DRS & `ComputeTAAU` |
| `cosmos-audio` | Client-only `kira` mixer, S64 acoustic ray tracing, `AudioBudgetController`, flood-fill Sabine reverb, ISO 9613-1 absorption, Doppler, `cpal`/`opus` capture & client-side spatial voice |
| `cosmos-asset-macros` | Hygiene-safe proc-macro compile-time registry validation and embedding |
| `cosmos-compiled-assets` | Precompiled static data tables embedded into engine binaries |
| `cosmos-test-harness` | Headless GPU harness, linear-HDR vs path-traced reference comparison, `blake3` 1/4/16-thread deterministic replay runner, world builder DSL |

## Crate dependency DAG

Every workspace member crate declares `[lints] workspace = true`. Dependency edges are strictly acyclic:

```
cosmos-core
  ↑
  ├── cosmos-asset-macros
  ├── cosmos-compiled-assets     ← cosmos-core, cosmos-asset-macros
  └── cosmos-voxel               ← cosmos-core
        ↑
        ├── cosmos-planet        ← cosmos-core, cosmos-voxel
        ├── cosmos-simulate      ← cosmos-core, cosmos-voxel
        ├── cosmos-physics       ← cosmos-core, cosmos-voxel
        ├── cosmos-industry      ← cosmos-core, cosmos-voxel, cosmos-simulate, cosmos-physics
        ├── cosmos-script        ← cosmos-core, cosmos-physics
        ├── cosmos-storage       ← cosmos-core, cosmos-voxel
        ├── cosmos-net           ← cosmos-core, cosmos-voxel, cosmos-physics
        ├── cosmos-render        ← cosmos-core, cosmos-voxel                        (client-only)
        └── cosmos-audio         ← cosmos-core, cosmos-voxel                        (client-only)

cosmos-engine                    ← cosmos-core, cosmos-compiled-assets, cosmos-voxel,
                                   cosmos-planet, cosmos-simulate, cosmos-physics,
                                   cosmos-industry, cosmos-script, cosmos-storage, cosmos-net

cosmos-server (binary)           ← cosmos-engine, cosmos-net, cosmos-storage        (NO render, NO audio, NO egui)
cosmos        (root client bin)  ← cosmos-engine, cosmos-render, cosmos-audio, cosmos-net, egui/winit
```

## Why this split matters

- **Explicit dependency flow**: no circular dependencies, clear layering.
- **Smaller compile units**: modifying simulation code does not recompile rendering code.
- **Clear domain boundaries**: each crate has a well-defined responsibility.
- **Reusable shared types**: `core` provides the vocabulary (coordinates, materials, voxels) used everywhere.
- **Separate runtime responsibilities**: client needs rendering + audio + egui; server needs only simulation + networking + storage.

## Data-driven configuration

Game content is primarily defined through TOML data files rather than code:

| File | Content | Loaded by |
|---|---|---|
| `assets/materials.toml` | ~30 materials with complete physical, thermal, mechanical, acoustic, optical, and behavioural properties (SI units) | `MaterialRegistry` in `cosmos-core` |
| `assets/reactions.toml` | Chemical reactions: reactant pairs + temperature threshold → products + enthalpy | `ReactionRegistry` in `cosmos-core` |
| `assets/planets.toml` | Planet definitions: centre, radius (m), mass (kg), seed, materials, atmosphere, ocean, spawn point, biome table, satellites | `PlanetRegistry` in `cosmos-planet` |
| `assets/biomes.toml` | Biome definitions (surface material, vegetation, creatures, ores, climate) | `BiomeRegistry` in `cosmos-planet` |
| `assets/pois.toml` | Points-of-interest definitions (ruins, wrecks, anomaly zones, loot tables) | POI placement in `cosmos-planet` |
| `assets/crops.toml` | ~15 crop definitions with growth stages, requirements, yields | `CropRegistry` in `cosmos-core` |
| `assets/machines.toml` | Machine block definitions | Machine system in `cosmos-industry` |
| `assets/recipes.toml` | Crafting recipes: inputs + outputs + duration + energy + temperature requirements | `RecipeRegistry` in `cosmos-core` |
| `assets/vegetation.toml` | Tree species (L-system rules, canopy parameters, biome mappings, growth stages) | `VegetationRegistry` in `cosmos-planet` |
| `assets/creatures.toml` | Creature definitions (body plan, locomotion, senses, behaviour template, stats, spawn, drops) | `CreatureRegistry` in `cosmos-core` |
| `assets/behavior_trees.toml` | Named behaviour DAG templates (reusable across creature species) | `BehaviourRegistry` in `cosmos-core` |
| `assets/creatures/*.vox` | Voxel body templates for each creature species | `BodyPlan` loader in `cosmos-core` |
| `assets/items.toml` | Item definitions (tools, equipment, consumables, components, fuel) | `ItemRegistry` in `cosmos-core` |
| `assets/achievements.toml` | Achievement tree: id, name, description, parent, criteria | `AchievementRegistry` |
| `assets/i18n/*.toml` | Localised string tables per language | `Localizer` in client |
| `assets/wit/processor.wit` | Single source of truth for the script API | `cosmos-script` (Wasm imports + RustPython mirroring) |
| `assets/scripts/examples/*.py` | Reference scripts loaded into the in-game editor as starter templates | `cosmos-script` editor |
| `assets/audio/**/*.ogg` | Sound effects and music tracks (Ogg Vorbis) | `cosmos-audio` |

Adding a new material, recipe, crop, or achievement is a data change — modify the TOML file and the registries load it automatically. No code changes needed for content additions. All loaders are fail-fast: undefined references panic with a typed error.

## Technology stack

The version column matches the workspace `Cargo.toml`. When the spec and `Cargo.toml` disagree, **`Cargo.toml` is authoritative**. Forward-looking versions are explicitly marked `(target)`.

### Rendering & UI

| Crate | Version | Purpose |
|---|---|---|
| `wgpu` | 27 | GPU abstraction for all 3D compute shader pipelines (Vulkan/Metal/DX12) |
| `winit` | 0.30 | Cross-platform windowing and input (`ApplicationHandler` API) |
| `naga` | 27 | WGSL shader parsing and capability validation |
| `naga_oil` (target) | 0.21 | Optional `#import` / `#ifdef REFERENCE_MODE` shader specialization |
| `encase` | 0.12 | Rust struct → WGSL-aligned GPU buffer layout |
| `bytemuck` | 1 | `Pod`/`Zeroable` zero-copy byte casts for GPU uploads |
| `egui` | 0.33 | Immediate-mode UI widgets (HUD, menus, script editor) |
| `egui-wgpu` | 0.33 | Final-pass raster UI overlay integration on `wgpu` |
| `egui-winit` | 0.33 | `winit` input bridge for `egui` |
| `fontdb` | 0.23 | Cross-platform CJK and monospace system/bundled font discovery |
| `rfd` | 0.15 | Native file dialogs for blueprint and identity key import/export |
| `image` | 0.25 | Lossless PNG/JPEG image encoding for screenshots and golden diffs |

### Math

| Crate | Version | Purpose |
|---|---|---|
| `glam` | 0.32 | Vec3/Vec4/Mat4/Quat, SIMD-accelerated, `fast-math` feature |
| `half` | 2 | `f16` type for G-buffer normals, voxel temperature half-precision storage |

### Noise and generation

| Crate | Version | Purpose |
|---|---|---|
| `fastnoise-lite` | 1.1 | CPU noise: Simplex/Perlin/Cellular/Value/Domain Warp. Has WGSL-portable algorithm for GPU shader porting |

### Data structures

| Crate | Version | Purpose |
|---|---|---|
| `smallvec` | 1.13 | Stack-allocated small vectors for short lists (active_systems, buffers) |
| `rustc-hash` | 2 | `FxHashMap` — 2-3× faster than SipHash for integer keys (ChunkCoord) |
| `petgraph` | 0.8 | `UnionFind` for structural connectivity (fracture), DAG topological sort for scheduling |
| `blake3` | 1 | Portable cryptographic hashing for deterministic replay world digests and AOT cache keys |
| `data-encoding` | 2 | RFC 4648 Base32 encoding for display short codes and invitation tokens |
| `zip` | 0.6 | Singleplayer save-slot export/import archives |
| `rand_core` | 0.6 | Seeded RNG trait foundation |
| `rand_pcg` (target) | 0.3 | Deterministic `Pcg64` generator backing `chunk_rng` |
| `enum-map` (target) | 3 | EnumMap-backed `ActiveChunks` registry (spec 04) |
| `strum` (target) | 0.27 | Enum iteration / count derives for `BodyPart`, `SimKind` |

### Parallelism and communication

| Crate | Version | Purpose |
|---|---|---|
| `rayon` | 1.11 | Data parallelism: chunk simulation/generation, S64 rebuild, mass computation via `par_iter` |
| `flume` | 0.12 | Lock-free MPMC channel: game thread ↔ render thread sync; rayon pipeline internals |

### Serialisation and compression

| Crate | Version | Purpose |
|---|---|---|
| `bitcode` | 0.6 | Fastest, smallest binary serialisation for network packets and persistence |
| `zstd` | 0.13 | Compression for chunk persistence (compression ratio priority) |
| `lz4_flex` | 0.13 | Compression for chunk network transfer (decompression speed priority) |
| `serde` | 1 | Derive-based deserialisation for material tables, config files |
| `toml` | 0.8 | Human-readable config format for all data tables |

### Networking

| Crate | Version | Purpose |
|---|---|---|
| `quinn` | 0.11 | QUIC protocol. Client ↔ authoritative server transport |
| `rcgen` | 0.14 | Runtime self-signed TLS certificate generation |
| `ed25519-dalek` | 2 | Player identity key pair generation, signing, and verification |
| `bip39` (target) | 2 | Mnemonic seed export/import for identity recovery (spec 09) |
| `tokio` | 1 (LTS) | Async runtime: network IO, disk IO, background tasks, server game loop |

### Storage

| Crate | Version | Purpose |
|---|---|---|
| `redb` | 3 | Embedded KV database, pure Rust, LMDB-inspired copy-on-write B-tree |

### Audio

| Crate | Version | Purpose |
|---|---|---|
| `kira` | 0.12 | Game audio engine: tweens, mixer, effects, spatial audio, clock system |
| `cpal` | 0.17 | Cross-platform microphone/audio input capture |
| `opus` | 0.3 | Opus codec for voice communication (low latency, high quality) |

### Scripting

| Crate | Version | Purpose |
|---|---|---|
| `wasmtime` | pinned release (never `"*"`) | Sandboxed Wasm component runtime with deterministic fuel and `Store::limiter` |
| `wit-parser` | 0.244 | `processor.wit` parsing and validation |
| `wit-component` | 0.244 | WIT metadata embedding and Wasm component encoding |
| `wat` | 1 | Text-format Wasm helper for tests and authoring |
| `rustpython-vm` | 0.4 | Embedded Python VM with deterministic bytecode step and memory quotas |

### 3D model import

| Crate | Version | Purpose |
|---|---|---|
| `gltf` | 1 | glTF 2.0 loader for city model import pipeline |

### Input

| Crate | Version | Purpose |
|---|---|---|
| `gilrs` | 0.11 | Cross-platform gamepad/controller input |

### Global allocator (target)

| Crate | Version | Purpose |
|---|---|---|
| `mimalloc` (target) | 0.1 | Per-thread free-list allocator. Eliminates malloc lock contention under heavy `rayon` parallelism (chunk generation, S64 rebuild, mass computation). Single-line setup: `#[global_allocator] static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;` |

### Infrastructure

| Crate | Version | Purpose |
|---|---|---|
| `thiserror` | 2 | Typed error definitions for library crates |
| `anyhow` | 1 | Convenient error propagation for application crates |
| `tracing` | 0.1 | Structured logging + span-based performance tracing (replaces println) |
| `tracing-subscriber` | 0.3 | Terminal/file output for tracing |
| `clap` | 4 | CLI argument parsing for server and tooling |
| `dirs` | 6 | Cross-platform standard directories (config/cache/data) for save and local AOT cache paths |
| `time` | 0.3 | Local wall-clock timestamp formatting for saves and logs |
| `quote` / `proc-macro2` | 1 | Token generation for `cosmos-asset-macros` |
| `tempfile` | 3 | Isolated temporary directories for storage and crash-recovery tests |

### Testing

| Crate | Version | Purpose |
|---|---|---|
| `criterion` | 0.8 | Microbenchmarks: chunk simulation, serialisation, noise generation |
| `proptest` | 1 | Property testing: phase change logic, fluid conservation, coordinate round-trip |

## Minimum host profile

The lowest hardware the server (and client) must remain playable on. This is referenced from spec 01 and spec 05:

- 4-core CPU (any desktop class from the last 8 years).
- 8 GB RAM.
- GPU exposing wgpu's `DOWNLEVEL_DEFAULTS` features plus compute storage textures.

The same scheduler and renderer run on this profile; concurrent active-chunk count and DRS internal resolution adapt automatically. No feature is disabled.

## Documentation constraints

The `specs/` directory follows these maintenance rules:

- Markdown only.
- English only.
- Faithful to [`AGENTS.md`](../AGENTS.md) invariants and the active workspace `Cargo.toml`.
- No invented implementation claims — describes the **target** design.
- No phase numbers or status checklists — delivery sequencing lives in GitHub issues.
- Forward-looking dependency versions are marked `(target)`.

## Shared source of truth

Two project-wide truth sources exist:

1. **The codebase** (`Cargo.toml` + source) — what is implemented and what versions are pinned.
2. **The `specs/` directory** — what is designed and committed.

When the two diverge, the codebase wins for versions and the spec wins for intent. A spec line that contradicts `Cargo.toml` should be corrected; a code change that contradicts a spec should either update the spec or be reconsidered.
