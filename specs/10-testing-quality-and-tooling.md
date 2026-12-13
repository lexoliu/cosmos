# 10. Testing, Quality, and Tooling

## Testing philosophy

The project is tested as an engineered simulation and rendering engine, not as a loose prototype. Every subsystem has automated tests. Visual verification separates **physical light transport** — comparing pre-tonemap linear HDR radiance from the real-time pipeline against the **path-traced reference renderer** (spec 05) — from **screen-space post-processing** assertions (bloom, pupil adaptation, and temporal upscaling). Simulation correctness is verified through SI conservation law checks, and determinism is enforced by cross-thread `blake3` world-checksum replay.

### Key principles

1. **Every PR must include tests**. New features and fixes require corresponding automated tests.
2. **Zero lint warnings across every crate**. Every member crate inherits `[lints] workspace = true`, enforced in CI via `cargo clippy --workspace --all-targets -- -D warnings`.
3. **Simulation determinism is an iron law**. Any change that breaks deterministic replay across thread counts is rejected.
4. **Linear-HDR reference verification**. Real-time lighting, reflection, volumetric, and atmosphere passes are compared in linear HDR radiance space against the built-in path-traced reference renderer on both local GPUs and Linux CI `lavapipe`.
5. **Performance must not regress**. `criterion` benchmarks track critical paths; regressions `> 10%` require investigation.
6. **All probabilistic simulation is seeded by `(world_seed, chunk_coord, tick, salt)`** (spec 04). Deterministic replay runs the exact same scenario under 1-, 4-, and 16-thread `rayon` pools in a single test and asserts identical `blake3` world digests.

## Test infrastructure

### Project structure

```
cosmos/
├── test-harness/                    # cosmos-test-harness — shared test infrastructure
│   ├── src/
│   │   ├── lib.rs
│   │   ├── headless_gpu.rs          # headless wgpu device creation (CI-compatible)
│   │   ├── world_builder.rs         # test world quick-construction DSL
│   │   ├── snapshot.rs              # render screenshot + pixel-level comparison
│   │   ├── reference.rs             # path-traced reference renderer harness
│   │   └── deterministic.rs         # deterministic simulation replay framework
│   └── Cargo.toml
├── tests/
│   ├── golden/                      # golden reference images (git LFS)
│   ├── render/                      # rendering integration tests
│   ├── simulation/                  # simulation integration tests
│   ├── physics/                     # physics integration tests
│   ├── network/                     # network integration tests
│   └── industry/                    # industry/agriculture integration tests
└── benches/                         # criterion performance benchmarks
```

### Headless GPU

`cosmos-test-harness::headless_gpu`:

```rust
pub fn create_headless_device() -> (wgpu::Device, wgpu::Queue) {
    // wgpu supports headless mode — no window required.
    // CI: software renderer (lavapipe / swiftshader).
    // Local: actual GPU.
}
```

### Snapshot and reference testing

`cosmos-test-harness::snapshot`:

```rust
pub struct SnapshotTest {
    pub name: &'static str,
    pub world_setup: fn(&mut VoxelWorld),
    pub camera: Camera,
    pub warmup_frames: u32,       // temporal ReSTIR / denoise / froxel convergence frames (default 32)
    pub reference_spp: u32,       // path-traced reference samples per pixel (default 256)
    pub linear_hdr_tolerance: f32,// RMSE / relative radiance tolerance before post-processing
}

pub enum SnapshotVerdict {
    Match,
    Mismatch { relative_rmse: f32, diff_image_path: PathBuf },
}
```

For light-transport scenes, the harness warms up the real-time pipeline for `warmup_frames` frames, reads back the **pre-post-processing linear HDR radiance buffer**, renders the identical scene through the stateless `REFERENCE_MODE` path tracer at `reference_spp`, and compares both linear HDR buffers against each other and against lossless committed reference baselines on every OS (no macOS-only `#[cfg]` gates and no lossy `.jpg` goldens). Screen-space post-processing stages (Bloom, Eye Adaptation, `ComputeTAAU`, HDR scRGB output) are verified by dedicated post-processing tests with synthetic HDR inputs.

### Deterministic replay

`cosmos-test-harness::deterministic`:

```rust
pub struct DeterministicReplay<I> {
    pub world_seed: u64,
    pub initial_world: WorldSnapshot,
    pub inputs: Vec<(u64, I)>,                      // (tick, input)
    pub expected_blake3_digests: Vec<(u64, [u8; 32])>, // (tick, blake3 world digest)
}
```

- **Portable hashing**: `WorldSnapshot` hashes chunks sorted by `ChunkCoord` using `blake3` (never `std::collections::hash_map::DefaultHasher`).
- **In-process cross-thread-count assertion**: each deterministic replay test builds three isolated `rayon::ThreadPoolBuilder` pools (`num_threads = 1`, `4`, `16`), runs the full simulation/physics/industry/script tick sequence on each pool, and asserts `digest_1 == digest_4 == digest_16 == expected`.

## Test layers

### 1. Unit tests (per-crate `#[cfg(test)]`)

Cover all pure logic functions. Key areas:

- **cosmos-core**: coordinate conversions (`WorldPos ↔ ChunkCoord + LocalPos`), index mapping, direction offsets, material loading/querying, reaction table matching, voxel temperature/pressure encoding round-trip.
- **cosmos-voxel**: ChunkData get/set correctness, is_uniform detection, dirty marking, VoxelWorld hash table operations, S64 tree build/query consistency.
- **cosmos-simulate**: single-chunk thermal convergence, phase change energy conservation, fluid volume conservation, seeded RNG reproducibility.
- **cosmos-physics**: mass property computation, inertia tensor symmetry, Euler integration accuracy, connectivity detection.
- **cosmos-net**: protocol serialisation/deserialisation round-trip, compression/decompression correctness, `BodyPart`-indexed `part_health` array round-trip.
- **cosmos-script**: sandbox safety (forbidden modules cannot be imported), quota enforcement, API parity between Python and Wasm runtimes for every WIT method.
- **cosmos-industry**: signal BFS propagation attenuation correctness, logic gate truth tables, recipe matching, power network Union-Find connectivity, conveyor item movement, crop growth stage transitions, soil moisture evaporation/absorption.
- **cosmos-storage**: schema versioning round-trip, migration chain end-to-end, refusal to open a database with `version > current`.

### 2. Property tests (proptest)

Verify invariants with randomly generated inputs.

**Coordinate round-trip**:

```rust
proptest! {
    #[test]
    fn world_pos_round_trip(x in any::<i64>(), y in any::<i64>(), z in any::<i64>()) {
        let wp = WorldPos { x, y, z };
        let (chunk, local) = wp.to_chunk_and_local();
        let wp2 = chunk.to_world_pos(local);
        prop_assert_eq!(wp, wp2);
    }
}
```

**S64 consistency**:

```rust
proptest! {
    #[test]
    fn s64_consistent_with_flat(materials in prop::array::uniform32(0u16..100)) {
        let chunk = ChunkData::from_flat(&materials);
        let s64 = S64Tree::build(&chunk);
        for i in 0..CHUNK_VOLUME {
            let pos = LocalPos::from_index(i);
            prop_assert_eq!(chunk.get(pos).material, s64.query(pos));
        }
    }
}
```

**Fluid volume conservation**:

```rust
proptest! {
    #[test]
    fn fluid_volume_conservation(initial_levels in vec(0u8..255, 1..100)) {
        let total_before: u64 = initial_levels.iter().map(|&l| l as u64).sum();
        let result = simulate_fluid_step(&initial_levels);
        let total_after: u64 = result.iter().map(|&l| l as u64).sum();
        prop_assert_eq!(total_before, total_after);
    }
}
```

**Key properties tested**:

- Coordinate conversion round-trip identity.
- S64 query matches flat array for all positions.
- Serialisation/deserialisation round-trip (bitcode/zstd/lz4).
- Fluid simulation volume conservation.
- Thermal conduction energy conservation (closed system total energy invariant).
- Phase change mass + energy conservation.
- Physics integration: momentum and angular momentum conservation.
- Connectivity: UnionFind result matches BFS result.
- Blueprint palette indirection: round-trip across mismatched MaterialRegistries by name.

### 3. Simulation conservation tests

Dedicated tests verifying physical/chemical conservation laws:

```rust
fn test_energy_conservation() {
    let mut world = TestWorld::sealed_box(size_m: 8, materials: [STONE, WATER]);
    world.set_temperature_gradient_k(300.0..600.0);
    let initial_energy_j = world.total_thermal_energy();
    for _ in 0..1000 { world.tick_thermal(); }
    let final_energy_j = world.total_thermal_energy();
    assert!((initial_energy_j - final_energy_j).abs() / initial_energy_j < 1e-6);
}

fn test_fluid_volume_conservation()              { /* sealed box, fluid redistribution */ }
fn test_mass_conservation_across_phase_change()  { /* melt + freeze cycle */ }
fn test_momentum_conservation_collision()        { /* two-body elastic collision */ }
fn test_angular_momentum_conservation()          { /* spinning body without external torque */ }
fn test_charge_conservation_signal_network()     { /* signal sources sum equals signal consumed */ }
```

### 4. Rendering visual regression tests

#### 4a. Physical transport scenes (real-time linear HDR vs path-traced reference)

| Test scene | World construction | Verification target |
|---|---|---|
| `shade_basic` | Single stone block + sunlight | Cook-Torrance BRDF + corner AO match linear-HDR reference |
| `shade_emission` | Emissive block in sealed dark room | Direct + bounced emission illuminates neighbours; zero sky leak |
| `shadow_directional` | Block + occluder | Soft solar disc shadow umbra/penumbra matches reference |
| `shadow_self` | L-shaped structure | Self-shadowing matches reference |
| `gi_cornell_box` | Enclosed room + red/green/white walls + area light | Multi-bounce colour bleeding matches reference |
| `gi_outdoor` | Open terrain | Sky hemisphere indirect illumination in shadow |
| `di_many_lights` | 64 emissive blocks scattered in dark chamber | ReSTIR DI converges to reference radiance distribution |
| `atmosphere_noon` | Planet surface, sun overhead | Bruneton Rayleigh/Mie zenith-to-horizon radiance |
| `atmosphere_sunset` | Planet surface, sun at horizon | Transmittance reddening + aerial perspective froxels |
| `atmosphere_space` | View of planet from orbit | Limb scattering rim + phase-lit surface |
| `water_flat` | Radial ocean surface + submerged floor | Fresnel reflection + secondary Snell refraction + Beer-Lambert absorption |
| `water_depth` | Submerged camera looking upward | Underwater attenuation, Henyey-Greenstein fog, Snell TIR window |
| `procedural_tex_stone` | Multi-material stone blocks | 3D triplanar noise + POM free of cube-edge seams |
| `volumetric_shaft` | Cave aperture + dusty air | Inscattered god-ray radiance |
| `clouds_cumulus` | Spherical cloud shell driven by CPU weather | Multi-scattered cumulus billows + dual-lobe HG silver lining |
| `sss_ice_backlit` | Thin ice wall + rear sunlight | Inward `-N` thickness transmission tint |
| `sss_leaves` | Canopy leaf layer + sunlight | Foliage wrap transmittance |
| `reflect_metal` | Smooth conductor (`roughness = 0.05`) | Sharp GGX specular reflection |
| `reflect_rough` | Rough conductor (`roughness = 0.5`) | Blurred GGX reflection with Kulla-Conty energy preservation |

#### 4b. Post-processing and presentation tests

| Test | Input / setup | Verification target |
|---|---|---|
| `bloom_energy_falloff` | Synthetic HDR point impulse (`emission = 10.0`) | Threshold extraction + radially monotonic 13-tap mip diffusion |
| `eye_adapt_cave` | Step transition from `0.01 cd/m²` cave to `10 000 cd/m²` exit | 64-bin histogram converges asymmetrically (`~1 s` brighten→darken pupil contraction, `~5 s` dilation) scaled by `dt` |
| `composite_hdr_surfaces` | High-dynamic-range ramp on `Bgra8UnormSrgb`, `Rgba8UnormSrgb`, `Rgba16Float` | Accurate `BGRA` vs `RGBA` channel order; AgX `[0,1]` compression on LDR; unclamped linear scRGB on `Rgba16Float` |
| `drs_zero_reallocation` | Step `RenderScale` across `1.0 → 0.5 → 1.0` | Texture allocation count stays constant; `ComputeTAAU` output remains free of out-of-bounds seam bleed |

**Workflow**:

1. Lossless linear-HDR / PNG reference images live under `tests/golden/` (tracked via Git LFS when large).
2. Headless tests run cross-platform on both hardware GPUs and Linux CI `lavapipe`.
3. `UPDATE_GOLDEN=1` regenerates reference baselines from `REFERENCE_MODE` for human visual diff review.

### 5. Network integration tests

In-process testing (no real network — flume channels simulate transport):

```rust
fn test_two_players_see_each_other() {
    let (server, clients) = TestHarness::spawn_local(num_clients: 2);
    clients[0].place_voxel(pos, STONE);
    server.tick_n(5);
    assert_eq!(clients[1].query_voxel(pos), STONE);
}

fn test_client_prediction_and_rollback() {
    let (server, clients) = TestHarness::spawn_local(num_clients: 1);
    clients[0].set_latency_ms(100);
    clients[0].move_forward();
    let predicted = clients[0].local_position();
    server.tick_n(10);
    let authoritative = server.player_position(0);
    assert_approx_eq!(predicted, authoritative, epsilon: 0.5);
}

fn test_no_shared_lock_over_voxelworld() {
    // Structural source/AST assertion scanning workspace Rust files to verify
    // `RwLock<VoxelWorld>` and `Mutex<VoxelWorld>` never appear in the codebase,
    // complemented by `clippy::disallowed_types` where applicable.
}
```

### 6. Persistence and crash recovery tests

```rust
fn test_crash_recovery() {
    let dir = tempdir();
    let mut server = Server::new(dir.path());
    server.generate_and_modify_world();
    let snapshot_hash = server.world_hash();
    drop(server);    // simulate crash: no graceful shutdown
    let server2 = Server::new(dir.path());
    let recovered_hash = server2.world_hash();
    assert_eq!(snapshot_hash, recovered_hash);    // event log replay restores state
}

fn test_schema_migration_chain() {
    let dir = tempdir();
    write_v1_database(dir.path());
    let server = Server::new(dir.path());        // triggers migrate_v1_to_v2, ..., to current
    assert_eq!(server.schema_version(), CURRENT_SCHEMA_VERSION);
    assert_eq!(server.read_canary_chunk().material(0,0,0), expected_after_migration);
}

fn test_schema_too_new_refused() {
    let dir = tempdir();
    write_database_with_version(dir.path(), CURRENT_SCHEMA_VERSION + 1);
    let err = Server::new(dir.path()).unwrap_err();
    assert!(matches!(err, ServerError::SchemaTooNew { .. }));
}
```

### 7. Script sandbox safety tests

```rust
#[test]
fn sandbox_blocks_os_module() {
    let runtime = create_sandboxed_runtime();
    let result = runtime.exec_python("import os; os.system('rm -rf /')");
    assert!(result.is_err());
}

#[test]
fn sandbox_blocks_network() {
    let runtime = create_sandboxed_runtime();
    let result = runtime.exec_python("import socket");
    assert!(result.is_err());
}

#[test]
fn quota_enforced() {
    let runtime = create_sandboxed_runtime();
    let result = runtime.exec_python("while True: pass");
    assert!(matches!(result, Err(QuotaExceeded { .. })));
}

#[test]
fn python_wasm_api_parity() {
    // For every method in processor.wit, run the same call sequence through both runtimes
    // and assert identical results.
}
```

### 8. Shader compilation check

```rust
#[test]
fn all_root_shaders_compile_under_baseline_limits() {
    // Compose every root compute pass, presentation shader (BGRA8, RGBA8, RGBA16F),
    // and REFERENCE_MODE specialization, then validate both through naga and on a
    // baseline HeadlessGpu device (with no unrequested features such as `f16`).
}
```

### 9. Performance benchmarks (criterion)

Continuously track critical-path performance to prevent regressions:

```
benches/
├── bench_chunk_ops.rs          # ChunkData get/set, S64 build, uniform check
├── bench_s64_build.rs          # flat → S64 conversion (uniform / sparse / dense chunks)
├── bench_ray_march.rs          # headless single-frame ray march timing
├── bench_simulation.rs         # thermal/fluid/granular single tick (1000 active chunks)
├── bench_serialize.rs          # bitcode + zstd/lz4 serialisation throughput
└── bench_noise.rs              # fastnoise-lite terrain generation (single chunk / batch)
```

CI saves criterion output as artifacts → trend tracking → regression >10% flagged as a warning that requires written justification.

## Subsystem verification matrix

Delivery ordering is tracked in GitHub issues via native sub-issue and blocking relations rather than static phase numbers. Every subsystem is gated by its automated verification suite:

| Subsystem | Verification contract | Automated test coverage |
|---|---|---|
| `cosmos-core` & `cosmos-voxel` | SI unit encodings, fail-fast registries, chunk memory safety | Coordinate round-trip proptest, `K*16` / `Pa/16` encoding round-trip, ~35 SI material/reaction bounds checks, `ChunkPool` recycling & persistence-backed eviction without RAM leak |
| `cosmos-planet` | 3D radial spherical generation | Radial sea-level & barometric pressure symmetry across all 6 poles + mid-latitudes, `domain_warp_3d` caves & radial speleothems, cross-chunk Poisson-disk radial L-system trees without seam clipping, BSP ruins & orbital `VoxelBody` wrecks |
| `cosmos-simulate` | Conservation laws & multi-thread determinism | Closed-system thermal + Clausius-Clapeyron phase-change mass/energy conservation (`< 1e-6`), radial fluid volume & ideal-gas `P ∝ T` checks, vacuum flame extinction + `ash`/`CO₂` stoichiometry, CPU weather precipitation, identical `blake3` world digests across 1/4/16 `rayon` threads |
| `cosmos-physics` | Rigid-body & orbital mechanics | Cube self-inertia + parallel-axis mass properties, world-space gyroscopic angular-momentum & collision linear-momentum conservation, 6-connected voxel `UnionFind` vs BFS fracture, numerical-vs-Kepler propagation & continuous SOI patching |
| `cosmos-render` | Reference-verified pure-compute 3D pipeline | All 19 linear-HDR physical transport scenes vs `REFERENCE_MODE` on headless Vulkan (`lavapipe`), post-processing assertions (bloom, histogram pupil adaptation, BGRA8/RGBA8/RGBA16F HDR, zero-reallocation DRS/`ComputeTAAU`), dynamic `VoxelBody` ray tracing |
| `cosmos-engine`, `cosmos-net`, `cosmos-storage` | Single-owner authority, crash recovery & network hardening | Zero-reload `Singleplayer → Host` (`0.0.0.0`) upgrade, pre-auth/post-auth frame bounds & zero-panic malformed-packet fuzzing, full 32-byte Ed25519 auth, QUIC chunk streams + Datagrams without head-of-line blocking, 60 Hz `rollback_to`, `redb` schema migrations & `EVENT_TABLE` crash recovery |
| `cosmos-script` & `cosmos-industry` | Deterministic sandboxed automation | 1:1 `processor.wit` Python↔Wasm parity, deterministic step/fuel & memory/table caps (top-level + `tick()`), absence of untrusted `Component::deserialize`, 16-channel signal BFS, `UnionFind` brownout power grids, belt/pipe item conservation, glass-greenhouse & offline catch-up |
| `cosmos-audio`, UI & Gameplay | Immersive survival, flight & localization | S64 acoustic occlusion, `P == 0` vacuum silence, Sabine `RT60`, Opus Datagram spatial voice, great-circle spherical walking, homeothermic `310.15 K` survival, atmosphere-to-orbit ship flight + `autopilot.py`, runtime `en`/`zh-CN`/`ja`/`ko` CJK rendering, `.cosmosbp` palette round-trip, BIP-39 recovery |

## CI pipeline

```yaml
# Fast per-change Linux CI gate (.github/workflows/ci.yml, <= 20 min per sharded test job)
stages:
  - python3 .github/scripts/affected_scope.py                  # exact package- & target-level affected scope
  - cargo fmt --all --check                                    # runs when Rust/fmt files change
  - cargo clippy <affected-targets> -- -D warnings             # strict workspace lint gate (covers libs, bins, tests, benches)
  - cargo nextest run <affected-fast-targets>                  # all affected member crates, root bin & integration tests, 1/4/16 determinism, lavapipe
  - cargo test --doc <affected-lib-packages>                   # library doc-tests
  - CI result                                                  # always-running aggregator gate for branch rulesets & merge queue

# Daily full certification (.github/workflows/nightly.yml on main + workflow_dispatch)
nightly:
  - cargo clippy --workspace --all-targets -- -D warnings      # full strict workspace lint gate
  - cargo nextest run --workspace                              # full suite including heavy root --lib world-prewarm tests + 1/4/16 determinism
  - cargo test --doc --workspace                               # all workspace doc-tests
  - cargo bench --workspace --no-run                           # release-profile benchmark compilation gate
```

CI environment:

- Linux-only hosted runners (`ubuntu-latest`) using `water-rs/stow@main` signed prebuilt and local compilation caches plus `mold`; cross-platform GPU consistency is guaranteed by `wgpu` (verified headlessly on `lavapipe` Vulkan), cross-platform audio by `kira`/`cpal`, and cross-platform system capabilities by `waterkit`.
- Per-change PR and merge-queue CI enforces tight job timeouts (`timeout-minutes: 15` for `lint`, `timeout-minutes: 20` for sharded `test-crates` and `test-client`) via exact package- and target-level affected-scope resolution (`.github/scripts/affected_scope.py`); longer-running workspace certification checks (the full root `--lib` world-prewarm unit suite and release-profile benchmark compilation) execute in `.github/workflows/nightly.yml`, which tracks failures on `main` via an auto-closing issue.
