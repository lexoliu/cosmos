# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Cosmos is a voxel-based space/survival game written in Rust (2024 edition). It has a client (windowed app with wgpu rendering + egui UI) and a headless server binary. The game features procedural planet generation, voxel manipulation, industrial automation, scripting (Wasmtime), networking (QUIC via quinn), and spatial audio.

## Build & Run Commands

```bash
# Build entire workspace
cargo build

# Run the client
cargo run

# Run the server
cargo run -p cosmos-server -- --storage cosmos-server.redb

# Run all tests
cargo test --workspace

# Run tests for a specific crate
cargo test -p cosmos-core
cargo test -p cosmos-server

# Run a single test by name
cargo test -p cosmos-server -- hello_and_subscribe

# Check compilation without building
cargo check --workspace
```

## Workspace Architecture

12 library crates + 1 server binary, orchestrated by the root `cosmos` binary (client):

- **`core`** — Shared types: `WorldPos`, `ChunkCoord`, `MaterialRegistry`, `AchievementRegistry`, recipes, reactions, crops. Almost every crate depends on this.
- **`voxel`** — Chunk storage, voxel data structures, dirty-tracking.
- **`planet`** — Planet definitions (`PlanetDef`, `PlanetRegistry`), noise-based chunk generation, `GameWorld` (owns voxel store + planet registry). Also contains gameplay helpers (inventory, voxel placement).
- **`simulate`** — Parallel simulation: thermal, fluid, granular, chemistry, weather. Uses `rayon`.
- **`physics`** — Rigid body dynamics, orbit mechanics, spatial partitioning, mass/body registries.
- **`render`** — Full compute-based wgpu 27 rendering pipeline. Multi-pass (raymarch → shade → shadow → GI → denoise → reflect → atmosphere → composite → bloom → upscale → present). Shaders in `assets/shaders/` (WGSL). `GpuContext` is the main entry point.
- **`audio`** — Spatial audio via `kira`/`cpal`, Opus voice codec.
- **`net`** — QUIC transport (`quinn`), packet protocol (`bitcode` serialization), prediction history, actor model, stream channels.
- **`script`** — Wasmtime-based scripting: `ScriptRuntime`, `ScriptValidator`, processor instances, compute chips.
- **`storage`** — Persistence via `redb` key-value store with `zstd`/`lz4` compression.
- **`industry`** — Machines, logistics networks, power grids, agriculture. Data-driven via TOML configs.
- **`server`** — Headless server binary. CLI via `clap`. Aggregates most crates.
- **`test-harness`** — Testing utilities including golden image comparison (JPEG export).

## Client Architecture

Entry: `src/main.rs` → `CosmosApp::bootstrap()` → `ClientRuntime::run()`.

- **`CosmosApp`** (`src/app.rs`) — Holds `AppScreen` state machine: `StartMenu → Loading → InGame → Settings → Exiting`. Owns registries (planets, materials, achievements) and `Localizer` (i18n: English/Japanese).
- **`ClientRuntime`** (`src/runtime.rs`) — Implements `winit::ApplicationHandler`. Integrates wgpu (`GpuContext`), egui (UI overlay), and the `RenderBridge` that encodes voxel data for the GPU.
- **`RenderBridge`** (`src/render_bridge.rs`) — Converts simulation voxel state into GPU-uploadable words.

## Data-Driven Configuration

All game data lives in `assets/*.toml`: planets, materials, achievements, recipes, machines, crops, reactions. Registries parse these via `include_str!` at compile time. I18n strings in `assets/i18n/{en,ja}.toml`.

## Key Dependencies

wgpu 27, winit 0.30, egui 0.33, hecs (ECS), glam (math), rayon (parallelism), tokio (async), quinn (QUIC), bitcode (serialization), redb (storage), kira/cpal (audio), wasmtime (scripting), fastnoise-lite (terrain gen).

## Rendering Pipeline

Full compute-shader pipeline in `render/`. Shaders are WGSL files in `assets/shaders/` with shared includes under `assets/shaders/common/`. The pipeline progresses: raymarch → shade → shadow → GI → denoise → reflect → atmosphere → water → volumetric → composite → bloom → exposure → upscale → present. `ComputePresenter` manages the final present pass. Surface format is negotiated at runtime (BGRA8 vs RGBA16F).
