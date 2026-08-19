# 11. Workspace and Code Organisation

## Repository shape

The root crate is the client application. The repository is a Rust workspace containing domain-specific library crates plus two binary targets (client and server).

```
cosmos/
├── Cargo.toml              # workspace root AND client crate [package]
├── src/                    # client entry (src/main.rs)
├── core/                   # cosmos-core
├── voxel/                  # cosmos-voxel
├── simulate/               # cosmos-simulate
├── physics/                # cosmos-physics
├── render/                 # cosmos-render
├── audio/                  # cosmos-audio
├── net/                    # cosmos-net
├── script/                 # cosmos-script
├── storage/                # cosmos-storage
├── planet/                 # cosmos-planet
├── industry/               # cosmos-industry
├── asset-macros/           # cosmos-asset-macros — proc-macro support for compile-time asset embedding
├── compiled-assets/        # cosmos-compiled-assets — binary blobs precompiled into the executable (shaders, voxel templates, etc.)
├── test-harness/           # cosmos-test-harness (dev-dependency)
├── server/                 # headless dedicated server binary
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

## Client binary = full engine

The root crate (`cosmos`) is the **client binary**. It contains the complete rendering engine, the complete server engine (`EmbeddedServer`), and the network layer. This enables three runtime modes (see spec 07):

```rust
pub enum ServerMode {
    Singleplayer { server: EmbeddedServer },
    Host         { server: EmbeddedServer, listener: quinn::Endpoint },
    Client       { endpoint: quinn::Endpoint },
}
```

There is no shared `Arc<RwLock<VoxelWorld>>` or `Arc<Mutex<VoxelWorld>>` anywhere. The `EmbeddedServer` owns the world on its game thread; the local client is one of its snapshot consumers. See spec 07 for the channel-based architecture.

## Dedicated server binary

The `server/` crate exists for **headless dedicated server** deployment — 24/7 cloud servers. It excludes rendering, audio, and egui, producing a smaller binary with lower resource usage. The game logic, simulation, physics, scripting, and networking are identical to the embedded server in the client.

## Crate responsibility summary

| Crate | Purpose |
|---|---|
| `cosmos-core` | Coordinates, materials, voxel types, reactions, crops, recipes, signals, directions, constants, creature/vegetation definitions, behaviour DAG types, item types. Depended on by every other crate. |
| `cosmos-voxel` | ChunkData, ChunkExtData, VoxelWorld, S64 builder, dirty tracking |
| `cosmos-simulate` | Thermal, fluid, granular, burning, chemistry, weather, EnumMap-backed `ActiveChunks`, vegetation growth, creature AI/spawning/needs |
| `cosmos-physics` | VoxelBody, mass properties, rigid body integration, collision, fracture (UnionFind), Kepler orbit + SOI patching |
| `cosmos-render` | wgpu context, compute pipeline, S64 GPU upload, ray march, shading, ReSTIR DI/GI, all post-processing, path-traced reference renderer, camera, input, quality, platform capabilities, DRS |
| `cosmos-audio` | kira integration, acoustic ray tracing, ISO 9613 absorption, dynamic reverb, medium effects, voice capture/codec pipeline, audio budget controller |
| `cosmos-net` | QUIC transport (quinn), protocol types, packet enums, prediction history, interest management, snapshot channel infrastructure |
| `cosmos-script` | Unified script host, RustPython runtime, Wasmtime component runtime, processor WIT bindings, script validator, compute chip/quota management, processor instance map, global budget enforcement |
| `cosmos-storage` | redb persistence facade, schema versioning + migrations, chunk/script/chat/event tables, storage worker, batch write orchestration |
| `cosmos-planet` | PlanetDef, PlanetRegistry, deterministic chunk generation (fastnoise-lite), biome parameters, VegetationRegistry, L-system evaluator, vegetation placement |
| `cosmos-industry` | Agriculture overlays, signal network, logistics, machines, mechanical components, power networks |
| `cosmos-asset-macros` | Proc-macro support for compile-time asset embedding |
| `cosmos-compiled-assets` | Binary blobs and structures precompiled into the executable (shaders, voxel templates, registry sources) |
| `cosmos-test-harness` | Headless GPU setup, snapshot comparison, path-traced reference renderer harness, deterministic replay framework, world builder DSL |

## Crate dependency DAG

```
cosmos-core                    (depended on by all crates)
  ↑
cosmos-voxel                   ← cosmos-core
  ↑
├── cosmos-planet              ← cosmos-core, cosmos-voxel
├── cosmos-simulate            ← cosmos-core, cosmos-voxel
├── cosmos-physics             ← cosmos-core, cosmos-voxel
├── cosmos-render              ← cosmos-core, cosmos-voxel (+ egui/wgpu)
├── cosmos-audio               ← cosmos-core, cosmos-voxel (+ kira)
├── cosmos-script              ← cosmos-core, cosmos-voxel (+ wasmtime)
├── cosmos-net                 ← cosmos-core, cosmos-voxel, cosmos-physics (+ quinn)
├── cosmos-storage             ← cosmos-core, cosmos-voxel (+ redb)
└── cosmos-industry            ← cosmos-core, cosmos-voxel, cosmos-simulate

cosmos (root/client)           ← all of the above + cosmos-asset-macros + cosmos-compiled-assets
server                         ← all except cosmos-render, cosmos-audio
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

### Rendering

| Crate | Version | Purpose |
|---|---|---|
| `wgpu` | 27 | GPU abstraction, all compute shader pipelines. Cross-platform (Vulkan/Metal/DX12/WebGPU) |
| `winit` | 0.30 | Cross-platform windowing and input. `ApplicationHandler` trait API |
| `naga_oil` | 0.21 | Shader modularity — `#define_import_path` / `#import` for composable shader files |
| `encase` | 0.12 | Rust struct → GPU buffer WGSL-aligned layout, automatic padding |
| `bytemuck` | 1 | `Pod`/`Zeroable` derive, zero-copy cast to `&[u8]` for GPU upload |
| `egui` | 0.33 | Immediate mode GUI: debug overlay, script editor, building UI, HUD |
| `egui-wgpu` | 0.33 | egui → wgpu render backend (direct integration, no eframe) |
| `egui-winit` | 0.33 | egui ← winit input event bridge |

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
| `bumpalo` | 3 | Bump allocator for per-frame temporary allocations (ray results, simulation intermediates) |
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
| `wasmtime` | `*` (workspace tracks latest stable) | Wasm component runtime (JIT/AOT), game script execution engine |
| `wit-parser` | 0.244 | Processor WIT world parsing and validation support |
| `wit-component` | 0.244 | Embeds WIT metadata and encodes deployable Wasm components |
| `wat` | 1 | Text-format Wasm helper for editor-side and test-side module authoring |
| `rustpython-vm` (target) | 0.4 | Python interpreter for the player-facing scripting front-end |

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
| `dirs` | 6 | Cross-platform standard directories (config/cache/data) for save paths |
| `puffin` | 0.20 | Frame-level profiler with GUI viewer |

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
- Faithful to the project's `CLAUDE.md` rules and the active workspace `Cargo.toml`.
- No invented implementation claims — describes the **target** design.
- No separate "completed vs planned" split — describes the system as a coherent whole.
- Forward-looking dependency versions are marked `(target)`.

## Shared source of truth

Two project-wide truth sources exist:

1. **The codebase** (`Cargo.toml` + source) — what is implemented and what versions are pinned.
2. **The `specs/` directory** — what is designed and committed.

When the two diverge, the codebase wins for versions and the spec wins for intent. A spec line that contradicts `Cargo.toml` should be corrected; a code change that contradicts a spec should either update the spec or be reconsidered.
