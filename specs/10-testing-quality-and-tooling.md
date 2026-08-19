# 10. Testing, Quality, and Tooling

## Testing philosophy

The project is tested as an engineered simulation/game system, not as a loose prototype. Every subsystem has automated tests. The rendering pipeline has visual regression tests against the **path-traced reference renderer** (spec 05) — the real-time output is judged against a physically-correct ground truth, not against an arbitrary saved image of itself. Simulation correctness is verified through conservation law checks. Determinism is enforced by replay.

### Key principles

1. **Every PR must include tests**. New features and fixes require corresponding tests.
2. **Zero clippy warnings**. Enforced via `-D warnings`.
3. **Simulation determinism is an iron law**. Any change that breaks deterministic replay is rejected before review.
4. **Golden image updates require human review and a path-traced reference**. Real-time output is compared against a path-traced reference of the same scene; the reference itself is regenerated when scene definitions change, with visual diff reviewed by a human before being committed.
5. **Performance must not regress**. criterion benchmarks flag significant regressions (>10%) for explanation.
6. **All probabilistic simulation is seeded by `(planet.seed, chunk_coord, tick, salt)`** (spec 04). CI runs the same seed twice with different thread counts and asserts identical output.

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

### Snapshot testing

`cosmos-test-harness::snapshot`:

```rust
pub struct SnapshotTest {
    pub name: &'static str,
    pub world_setup: fn(&mut VoxelWorld),
    pub camera: Camera,
    pub render_passes: Vec<RenderPassKind>,
    pub tolerance: f32,           // pixel difference tolerance against the path-traced reference
}

pub enum SnapshotVerdict {
    Match,
    Mismatch { diff_percentage: f32, diff_image_path: PathBuf },
}
```

The snapshot harness renders the same scene twice — once through the real-time pipeline, once through the path-traced reference. Both outputs are compared against each other and against the committed reference image. Three-way comparison catches regressions in either renderer.

### Deterministic replay

`cosmos-test-harness::deterministic`:

```rust
pub struct DeterministicReplay {
    pub seed: u64,
    pub initial_world: WorldSnapshot,
    pub inputs: Vec<(u64, GameInput)>,              // (tick, input)
    pub expected_checksums: Vec<(u64, u64)>,         // (tick, world_hash)
}
```

- **Record mode**: normal execution, compute world hash every N ticks → write `.replay` file.
- **Replay mode**: load `.replay`, replay all inputs, compare hash at each checkpoint tick.
- **Cross-thread-count check**: CI replays each `.replay` file with rayon thread counts of 1, 4, and 16. Hashes must match across all three. This catches any non-deterministic scheduling that escaped the simulation order rules.
- **Purpose**: detect simulation non-determinism bugs (multi-thread races, floating-point ordering, hash-iteration order).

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

### 4. Rendering visual regression tests (golden image vs path-traced reference)

Each rendering pass is tested independently against a path-traced reference of the same scene. The reference renderer (spec 05) renders the scene at high spp without temporal accumulation; that image is the ground truth. The real-time renderer's output is compared against it within a tolerance.

| Test scene | World construction | Verification target |
|---|---|---|
| `shade_basic` | Single stone block + sunlight | Cook-Torrance BRDF correct, AO darkens corners, matches reference within tolerance |
| `shade_emission` | Emissive block | Emission correctly written to output |
| `shadow_directional` | Block + occluder | Shadow region correct, soft edge transition |
| `shadow_self` | L-shaped structure | Self-shadowing correct |
| `gi_cornell_box` | Enclosed room + coloured walls | Colour bleeding (red wall tints adjacent white wall) matches reference |
| `gi_outdoor` | Open terrain | Sky light illuminates shadow areas |
| `di_many_lights` | 64 emissive blocks scattered around camera | ReSTIR DI converges to reference distribution |
| `atmosphere_noon` | Planet surface, sun overhead | Blue sky |
| `atmosphere_sunset` | Planet surface, sun at horizon | Orange-red gradient |
| `atmosphere_space` | View of planet from space | Atmospheric rim glow |
| `water_flat` | Water surface + reflected object | Fresnel reflection correct |
| `water_depth` | Underwater viewpoint | Absorption colouring correct |
| `procedural_tex_stone` | Multiple stone types | Texture variation, triplanar seam elimination |
| `volumetric_shaft` | Opening + particulate atmosphere | Light shaft visible |
| `clouds_cumulus` | Cloud layer above planet | Volumetric shape + multi-scattered lighting + silver lining |
| `sss_ice_backlit` | Thin ice + backlight | Translucent blue-white glow |
| `sss_leaves` | Leaf layer + sunlight | Leaf light transmission |
| `bloom_emission` | Emissive block (emission=10) + dark environment | Bloom glow diffusion |
| `eye_adapt_cave` | Cave looking toward exit | Exit not overexposed, cave interior visible |
| `reflect_metal` | Metal block | GGX specular reflection + environment mapping |
| `reflect_rough` | Rough metal block | Blurry reflection (roughness=0.5) |
| `composite_hdr` | High-brightness areas | AgX tone mapping prevents overexposure |

**Workflow**:

1. First run: render scene with reference renderer → human review → confirm → save as golden image in `tests/golden/`.
2. Subsequent CI runs: render scene with both real-time and reference renderers → compare both against the committed golden and against each other → difference exceeds tolerance → test fails.
3. After shader modification: `cargo test --test render` → if expected change → human reviews the new reference image → `UPDATE_GOLDEN=1 cargo test` to update.
4. Golden images managed via git LFS.

**CI tolerance**: slightly higher than local (0.05 vs 0.02) due to software renderer floating-point precision differences.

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

fn test_no_arc_rwlock_voxelworld() {
    // Compile-time check via macro: any `Arc<RwLock<VoxelWorld>>` or `Arc<Mutex<VoxelWorld>>`
    // present in the workspace fails this test.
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
fn all_shaders_compile() {
    let shader_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/shaders");
    for entry in glob::glob(shader_dir.join("**/*.wgsl")) {
        let source = std::fs::read_to_string(entry.path()).unwrap();
        let module = compose_and_validate(&source);   // naga-oil preprocessor → naga validation
        assert!(module.is_ok(), "Shader {} failed: {:?}", entry.path().display(), module.err());
    }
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

## Per-phase verification matrix

This matrix mirrors spec 00 phase numbering. Each row links the phase milestone to the automated test coverage that proves it is done.

| Phase | Milestone verification | Automated test coverage |
|---|---|---|
| 0 | `cargo check --workspace` | Coordinate conversion proptest, material/reaction table loading, direction enum, voxel encoding round-trip |
| 1 | Single voxel rendered with PBR + HDR + path-traced reference | S64 proptest, `shade_basic` golden vs path-traced reference, shader compilation check, HDR buffer format verification |
| 2 | Walk on spherical planet + spawn point + terrain | Planet generation determinism, chunk cache hit rate, `atmosphere_noon` golden |
| 3 | Water flows, sand falls, fire burns, wind blows | Energy/volume/mass conservation tests (including radiation + convection), deterministic replay across 1/4/16 threads, phase change proptest, wind field gradient direction correctness |
| 4 | Ship flies, collides, fractures, orbits | Momentum + angular momentum conservation, inertia tensor symmetry, BFS vs UnionFind connectivity, Kepler orbit propagation accuracy, SOI switching continuity |
| 5 | Full ray-traced image (PBR+HDR+SSS+clouds+bloom+ReSTIR DI/GI) | All golden image tests against path-traced reference (20+ scenes), ray march benchmark, LUT precomputation correctness, tone mapping range verification |
| 6 | Through-wall muffling + underwater low-frequency + vacuum silence | Acoustic DDA consistency with render DDA, ISO 9613 absorption table values, audio budget controller hits target |
| 7 | Python and Wasm both control a robot via the same WIT world | Sandbox safety tests, quota tests, Python-Wasm API parity for every WIT method |
| 8 | Multiplayer: players see each other, no Arc<RwLock<VoxelWorld>> | In-process client-server integration tests, protocol round-trip proptest, identity export/import round-trip, compile-time check that the global lock pattern is absent |
| 9 | `kill -9` recovery + schema migration | Crash recovery test, event log replay consistency, schema migration chain, schema-too-new refusal |
| 10 | Brush / blueprint / symmetry | Blueprint serialisation round-trip, brush coverage correctness, palette indirection across mismatched registries |
| 11 | Actor DAG parallel + no collision clipping + cross-thread determinism | Scheduling determinism (1/4/16 threads), load balancing metric assertions |
| 12 | glTF import and walkthrough | Voxelisation parity correctness, known model voxel count assertions |
| 12b | Creature spawns, perceives, pathfinds, attacks | Behaviour DAG evaluation correctness, S64 sight ray cast consistency, pathfinding connectivity, body part damage degradation, spawn condition filtering |
| 12c | Tree generated via L-system, grows through stages | L-system determinism proptest, vegetation placement Poisson disk spacing, growth stage transitions, fire spread through canopy |
| 13 | Plant → grow → harvest full cycle | Crop growth deterministic replay, soil moisture conservation, irrigation fluid coupling correctness, greenhouse condition satisfaction, offline catch-up correctness |
| 14 | Signal → gate → machine → conveyor → output | Signal BFS proptest, recipe round-trip, power network Union-Find consistency, logistics item conservation |

## CI pipeline

```yaml
# Conceptual CI flow (GitHub Actions)
stages:
  - cargo check --workspace                                   # compilation check
  - cargo clippy -- -D warnings                                # lint, zero warnings
  - cargo test --workspace                                     # unit + proptest + integration
  - cargo test --test render                                   # golden image regression vs path-traced reference (requires lavapipe)
  - cargo test --test deterministic --threads 1                # determinism single-thread
  - cargo test --test deterministic --threads 4                # determinism 4-thread
  - cargo test --test deterministic --threads 16               # determinism 16-thread
  - cargo bench --no-run                                       # bench compilation check
  - cargo bench (nightly scheduled)                            # full performance benchmarks (periodic)
```

CI environment:

- Headless GPU via `lavapipe` (Vulkan software renderer) or `swiftshader`.
- Optional: multi-backend matrix testing (Vulkan + Metal + DX12).
- Golden image tolerance slightly relaxed for software renderers.
