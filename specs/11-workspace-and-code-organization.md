# 11. Workspace and Code Organization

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
├── test-harness/           # cosmos-test-harness (dev-dependency)
├── server/                 # headless dedicated server binary
├── assets/
│   ├── materials.toml
│   ├── reactions.toml
│   ├── planets.toml
│   ├── crops.toml
│   ├── machines.toml
│   ├── recipes.toml
│   ├── achievements.toml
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
│       └── voxelize.wgsl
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

The root crate (`cosmos`) is the **client binary**. It contains the complete rendering engine, the complete server engine (`EmbeddedServer`), and the network layer. This enables three runtime modes:

```rust
pub enum ServerMode {
    /// Singleplayer: embedded server, shared memory, no network
    Singleplayer { world: Arc<RwLock<VoxelWorld>> },

    /// Host mode: embedded server + QUIC listener open
    Host { world: Arc<RwLock<VoxelWorld>>, listener: quinn::Endpoint },

    /// Pure client: connects to remote server
    Client { endpoint: quinn::Endpoint },
}
```

- **Singleplayer**: the client and embedded server share the same `VoxelWorld` via `Arc<RwLock>`. Zero network overhead. The player starts here.
- **Host**: the player clicks "Invite Friends" → `Singleplayer` seamlessly upgrades to `Host`. The existing `EmbeddedServer` starts a quinn listener on a port. Friends connect via QUIC. The host player continues using shared memory (zero overhead); remote players use QUIC. The world does not interrupt or reload.
- **Client**: pure remote connection to a dedicated server or another player's hosted game.

```rust
impl EmbeddedServer {
    /// Singleplayer → Host, seamless transition
    fn open_to_network(&mut self, port: u16) -> Result<SocketAddr> {
        let endpoint = quinn::Endpoint::server(config, addr)?;
        tokio::spawn(accept_connections(endpoint, self.world.clone()));
        Ok(addr)
    }
}
```

## Dedicated server binary

The `server/` crate exists for **headless dedicated server** deployment — 24/7 cloud servers. It excludes rendering, audio, and egui, producing a smaller binary with lower resource usage. The game logic, simulation, physics, scripting, and networking are identical to the embedded server in the client.

## Crate responsibility summary

| Crate | Purpose |
|-------|---------|
| `cosmos-core` | Coordinates, materials, voxel types, reactions, crops, recipes, signals, directions, constants, creature/vegetation definitions, behavior tree types. Depended on by every other crate. |
| `cosmos-voxel` | ChunkData, ChunkExtData, VoxelWorld, S64 builder, dirty tracking |
| `cosmos-simulate` | Thermal, fluid, granular, burning, chemistry, weather, active chunk tracking, vegetation growth, creature AI/spawning/needs |
| `cosmos-physics` | VoxelBody, mass properties, rigid body integration, collision, fracture (UnionFind), orbit |
| `cosmos-render` | wgpu context, compute pipeline, S64 GPU upload, ray march, shading, all post-processing, camera, input, quality, platform capabilities, DRS |
| `cosmos-audio` | kira integration, acoustic ray tracing, dynamic reverb, medium effects, voice capture/codec pipeline |
| `cosmos-net` | QUIC transport (quinn), protocol types, packet enums, prediction history, interest management |
| `cosmos-script` | Unified script host, RustPython runtime, Wasmtime component runtime, WIT bindings, script validator, compute chip/quota management, processor instance map |
| `cosmos-storage` | redb persistence facade, chunk/script/chat/event tables, storage worker, batch write orchestration |
| `cosmos-planet` | PlanetDef, PlanetRegistry, deterministic chunk generation (fastnoise-lite), biome parameters, VegetationRegistry, L-system evaluator, vegetation placement |
| `cosmos-industry` | Agriculture overlays, signal network, logistics, machines, mechanical components, power networks |
| `cosmos-test-harness` | Headless GPU setup, snapshot comparison, deterministic replay framework, world builder DSL |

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

cosmos (root/client)           ← all of the above
server                         ← all except cosmos-render, cosmos-audio
```

## Why this split matters

- **Explicit dependency flow**: no circular dependencies, clear layering
- **Smaller compile units**: modifying simulation code does not recompile rendering code
- **Clear domain boundaries**: each crate has a well-defined responsibility
- **Reusable shared types**: `core` provides the vocabulary (coordinates, materials, voxels) used everywhere
- **Separate runtime responsibilities**: client needs rendering + audio + egui; server needs only simulation + networking + storage

## Data-driven configuration

Game content is primarily defined through TOML data files rather than code:

| File | Content | Loaded by |
|------|---------|-----------|
| `assets/materials.toml` | ~30 materials with complete physical, thermal, mechanical, acoustic, optical, and behavioral properties | `MaterialRegistry` in `cosmos-core` |
| `assets/reactions.toml` | Chemical reactions: reactant pairs + temperature threshold → products + heat | `ReactionRegistry` in `cosmos-core` |
| `assets/planets.toml` | Planet definitions: center, radius, seed, materials, atmosphere, ocean, spawn point | `PlanetRegistry` in `cosmos-planet` |
| `assets/crops.toml` | ~15 crop definitions with growth stages, requirements, yields | `CropRegistry` in `cosmos-core` |
| `assets/machines.toml` | Machine block definitions | Machine system in `cosmos-industry` |
| `assets/recipes.toml` | Crafting recipes: inputs + outputs + duration + energy + temperature requirements | `RecipeRegistry` in `cosmos-core` |
| `assets/vegetation.toml` | Tree species (L-system rules, canopy parameters, biome mappings, growth stages) | `VegetationRegistry` in `cosmos-planet` |
| `assets/creatures.toml` | Creature definitions (body plan, locomotion, senses, behavior template, stats, spawn, drops) | `CreatureRegistry` in `cosmos-core` |
| `assets/behavior_trees.toml` | Named behavior tree templates (reusable across creature species) | `BehaviorTreeRegistry` in `cosmos-core` |
| `assets/creatures/*.vox` | Voxel body templates for each creature species | `BodyPlan` loader in `cosmos-core` |
| `assets/items.toml` | Item definitions (tools, equipment, consumables, components, fuel) | `ItemRegistry` in `cosmos-core` |
| `assets/biomes.toml` | Biome definitions (surface material, vegetation, creatures, ores, climate) | `BiomeRegistry` in `cosmos-planet` |
| `assets/achievements.toml` | Achievement tree: id, name, description, parent, criteria | `AchievementRegistry` |
| `assets/locales/*.toml` | Localized string tables per language (en.toml, zh-CN.toml, etc.) | `Localizer` in client |
| `assets/audio/**/*.ogg` | Sound effects and music tracks (Ogg Vorbis) | `cosmos-audio` |

Adding a new material, recipe, crop, or achievement is a data change — modify the TOML file and the registries load it automatically. No code changes needed for content additions.

## Technology stack

### Rendering

| Crate | Version | Purpose |
|-------|---------|---------|
| `wgpu` | 29 | GPU abstraction, all compute shader pipelines. Cross-platform (Vulkan/Metal/DX12/WebGPU) |
| `winit` | 0.30 | Cross-platform windowing and input. `ApplicationHandler` trait API |
| `naga-oil` | 0.22 | Shader modularity — `#define_import_path` / `#import` for composable shader files |
| `encase` | 0.12 | Rust struct → GPU buffer WGSL-aligned layout, automatic padding |
| `bytemuck` | 1 | `Pod`/`Zeroable` derive, zero-copy cast to `&[u8]` for GPU upload |
| `egui` | 0.33 | Immediate mode GUI: debug overlay, script editor, building UI, HUD |
| `egui-wgpu` | 0.33 | egui → wgpu render backend (direct integration, no eframe) |
| `egui-winit` | 0.33 | egui ← winit input event bridge |

### Math

| Crate | Version | Purpose |
|-------|---------|---------|
| `glam` | 0.32 | Vec3/Vec4/Mat4/Quat, SIMD-accelerated, `fast-math` feature |
| `half` | 2 | f16 type for G-buffer normals, voxel temperature half-precision storage |

### Noise and generation

| Crate | Version | Purpose |
|-------|---------|---------|
| `fastnoise-lite` | 1.1 | CPU noise: Simplex/Perlin/Cellular/Value/Domain Warp. Has WGSL-portable algorithm for GPU shader porting |

### Data structures

| Crate | Version | Purpose |
|-------|---------|---------|
| `smallvec` | 1.13 | Stack-allocated small vectors for short lists (active_systems, buffers) |
| `rustc-hash` | 2 | `FxHashMap` — 2-3× faster than SipHash for integer keys (ChunkCoord) |
| `petgraph` | 0.8 | `UnionFind` for structural connectivity (fracture), DAG topological sort for scheduling |
| `bumpalo` | 3 | Bump allocator for per-frame temporary allocations (ray results, simulation intermediates) |

### Parallelism and communication

| Crate | Version | Purpose |
|-------|---------|---------|
| `rayon` | 1.11 | Data parallelism: chunk simulation/generation, S64 rebuild, mass computation via `par_iter` |
| `flume` | 0.12 | Lock-free MPMC channel: game thread ↔ render thread sync; rayon pipeline internals |

### Serialization and compression

| Crate | Version | Purpose |
|-------|---------|---------|
| `bitcode` | 0.6 | Fastest, smallest binary serialization for network packets and persistence |
| `zstd` | 0.13 | Compression for chunk persistence (compression ratio priority) |
| `lz4_flex` | 0.13 | Compression for chunk network transfer (decompression speed priority, 3168 MiB/s) |
| `serde` | 1 | Derive-based deserialization for material tables, config files |
| `toml` | 1.0 | Human-readable config format for all data tables |

### Networking

| Crate | Version | Purpose |
|-------|---------|---------|
| `quinn` | 0.11 | QUIC protocol. Client ↔ authoritative server transport |
| `rcgen` | 0.14 | Runtime self-signed TLS certificate generation |
| `ed25519-dalek` | 2 | Player identity key pair generation, signing, and verification |
| `tokio` | 1 (LTS) | Async runtime: network IO, disk IO, background tasks, server game loop |

### Storage

| Crate | Version | Purpose |
|-------|---------|---------|
| `redb` | 3 | Embedded KV database, pure Rust, LMDB-inspired copy-on-write B-tree |

### Audio

| Crate | Version | Purpose |
|-------|---------|---------|
| `kira` | 0.12 | Game audio engine: tweens, mixer, effects, spatial audio, clock system |
| `cpal` | 0.17 | Cross-platform microphone/audio input capture |
| `opus` | 0.3 | Opus codec for voice communication (low latency, high quality) |

### Scripting

| Crate | Version | Purpose |
|-------|---------|---------|
| `wasmtime` | 43 | Wasm component runtime (JIT/AOT), game script execution engine |
| `wit-parser` | 0.244 | Processor WIT world parsing and validation support |
| `wit-component` | 0.244 | Embeds WIT metadata and encodes deployable Wasm components |
| `wat` | 1 | Text-format Wasm helper for editor-side and test-side module authoring |

### 3D model import

| Crate | Version | Purpose |
|-------|---------|---------|
| `gltf` | 1 | glTF 2.0 loader for city model import pipeline |

### Input

| Crate | Version | Purpose |
|-------|---------|---------|
| `gilrs` | 0.11 | Cross-platform gamepad/controller input |

### Global allocator

| Crate | Version | Purpose |
|-------|---------|---------|
| `mimalloc` | 0.1 | Per-thread free-list allocator. Eliminates malloc lock contention under heavy `rayon` parallelism (chunk generation, S64 rebuild, mass computation). Single-line setup: `#[global_allocator] static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;` |

### Infrastructure

| Crate | Version | Purpose |
|-------|---------|---------|
| `thiserror` | 2 | Typed error definitions for library crates |
| `anyhow` | 1 | Convenient error propagation for application crates |
| `tracing` | 0.1 | Structured logging + span-based performance tracing (replaces println) |
| `tracing-subscriber` | 0.3 | Terminal/file output for tracing |
| `clap` | 4 | CLI argument parsing for server and tooling |
| `dirs` | 6 | Cross-platform standard directories (config/cache/data) for save paths |
| `puffin` | 0.20 | Frame-level profiler with GUI viewer |

### Testing

| Crate | Version | Purpose |
|-------|---------|---------|
| `criterion` | 0.8 | Microbenchmarks: chunk simulation, serialization, noise generation |
| `proptest` | 1 | Property testing: phase change logic, fluid conservation |

## Documentation constraints

The `specs/` directory follows these maintenance rules:

- Markdown only
- English only
- Faithful to both the repository and the active plan
- No invented implementation claims
- No separate "completed vs planned" split — describes the system as a coherent whole

## Shared source of truth

Two project-wide truth sources exist:

1. **The codebase** — what is implemented
2. **The active plan file** — what is designed and committed

The `specs/` directory bridges them into readable technical documentation for engineering onboarding and ongoing reference.
