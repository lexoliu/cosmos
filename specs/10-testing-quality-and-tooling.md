# 10. Testing, Quality, and Tooling

## Testing philosophy

The project is tested as an engineered simulation/game system, not as a loose prototype. Every subsystem has automated tests. The rendering pipeline has visual regression tests. Simulation correctness is verified through conservation law checks.

### Key principles

1. **Every PR must include tests**: new features and fixes require corresponding tests
2. **Zero clippy warnings**: enforced via `-D warnings`
3. **Simulation determinism is an iron law**: any change that breaks determinism must be caught by replay tests
4. **Golden image updates require human review**: reference images are never auto-updated; PRs must include screenshot comparisons
5. **Performance must not regress**: criterion benchmarks flag significant regressions (>10%) for explanation

## Test infrastructure

### Project structure

```
cosmos/
├── test-harness/                    # cosmos-test-harness — shared test infrastructure crate
│   ├── src/
│   │   ├── lib.rs
│   │   ├── headless_gpu.rs          # headless wgpu device creation (CI-compatible)
│   │   ├── world_builder.rs         # test world quick-construction DSL
│   │   ├── snapshot.rs              # render screenshot + pixel-level comparison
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
    // wgpu supports headless mode — no window required
    // CI: software renderer (lavapipe / swiftshader)
    // Local: actual GPU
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
    pub tolerance: f32,           // pixel difference tolerance (0.0 = exact, default 0.02)
}

pub enum SnapshotVerdict {
    Match,
    Mismatch { diff_percentage: f32, diff_image_path: PathBuf },
}
```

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

- **Record mode**: normal execution, compute world hash every N ticks → write `.replay` file
- **Replay mode**: load `.replay`, replay all inputs, compare hash at each checkpoint tick
- **Purpose**: detect simulation non-determinism bugs (multi-thread races, floating-point ordering)
- **Constraint**: rayon parallel simulation must use deterministic scheduling (fixed chunk processing order)
- **CI**: every commit replays known replay files; hashes must match exactly

## Test layers

### 1. Unit tests (per-crate `#[cfg(test)]`)

Cover all pure logic functions. Key areas:

- **cosmos-core**: coordinate conversions (`WorldPos ↔ ChunkCoord + LocalPos`), index mapping, direction offsets, material loading/querying, reaction table matching
- **cosmos-voxel**: ChunkData get/set correctness, is_uniform detection, dirty marking, VoxelWorld hash table operations, S64 tree build/query consistency
- **cosmos-simulate**: single-chunk thermal convergence, phase change energy conservation, fluid volume conservation
- **cosmos-physics**: mass property computation, inertia tensor symmetry, Euler integration accuracy, connectivity detection
- **cosmos-net**: protocol serialization/deserialization round-trip, compression/decompression correctness
- **cosmos-script**: sandbox safety (forbidden modules cannot be imported), quota enforcement, API return value correctness
- **cosmos-industry**: signal BFS propagation attenuation correctness, logic gate truth tables, recipe matching, power network Union-Find connectivity, conveyor item movement, crop growth stage transitions, soil moisture evaporation/absorption

### 2. Property tests (proptest)

Verify invariants with randomly generated inputs:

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

- Coordinate conversion round-trip identity
- S64 query matches flat array for all positions
- Serialization/deserialization round-trip (bitcode/zstd/lz4)
- Fluid simulation volume conservation
- Thermal conduction energy conservation (closed system total energy invariant)
- Phase change mass conservation
- Physics integration: momentum conservation (no external force), angular momentum conservation
- Connectivity: UnionFind result matches BFS result

### 3. Simulation conservation tests

Dedicated tests verifying physical/chemical conservation laws:

```rust
fn test_energy_conservation() {
    let mut world = TestWorld::sealed_box(size: 8, materials: [STONE, WATER]);
    world.set_temperature_gradient(300.0..600.0);
    let initial_energy = world.total_thermal_energy();
    for _ in 0..1000 { world.tick_thermal(); }
    let final_energy = world.total_thermal_energy();
    assert!((initial_energy - final_energy).abs() / initial_energy < 1e-6);
}

fn test_fluid_volume_conservation() { /* sealed box, fluid redistribution */ }
fn test_mass_conservation_across_phase_change() { /* melt + freeze cycle */ }
fn test_momentum_conservation_collision() { /* two-body elastic collision */ }
```

### 4. Rendering visual regression tests (golden image)

Each rendering pass is tested independently against reference images:

| Test scene | World construction | Verification target |
|------------|-------------------|---------------------|
| `shade_basic` | Single stone block + sunlight | Cook-Torrance BRDF correct, AO darkens corners |
| `shade_emission` | Emissive block | Emission correctly written to output |
| `shadow_directional` | Block + occluder | Shadow region correct, soft edge transition |
| `shadow_self` | L-shaped structure | Self-shadowing correct |
| `gi_cornell_box` | Enclosed room + colored walls | Color bleeding (red wall tints adjacent white wall) |
| `gi_outdoor` | Open terrain | Sky light illuminates shadow areas |
| `atmosphere_noon` | Planet surface, sun overhead | Blue sky |
| `atmosphere_sunset` | Planet surface, sun at horizon | Orange-red gradient |
| `atmosphere_space` | View of planet from space | Atmospheric rim glow |
| `water_flat` | Water surface + reflected object | Fresnel reflection correct |
| `water_depth` | Underwater viewpoint | Absorption coloring correct |
| `procedural_tex_stone` | Multiple stone types | Texture variation, triplanar seam elimination |
| `volumetric_shaft` | Opening + particulate atmosphere | Light shaft visible |
| `clouds_cumulus` | Cloud layer above planet | Volumetric shape + lighting + silver lining |
| `sss_ice_backlit` | Thin ice + backlight | Translucent blue-white glow |
| `sss_leaves` | Leaf layer + sunlight | Leaf light transmission |
| `bloom_emission` | Emissive block (emission=10) + dark environment | Bloom glow diffusion |
| `eye_adapt_cave` | Cave looking toward exit | Exit not overexposed, cave interior visible |
| `reflect_metal` | Metal block | GGX specular reflection + environment mapping |
| `reflect_rough` | Rough metal block | Blurry reflection (roughness=0.5) |
| `composite_hdr` | High-brightness areas | AgX tone mapping prevents overexposure |

**Workflow**:

1. First run: generate image → human review → confirm → save as golden image in `tests/golden/`
2. Subsequent runs: render → compare against golden → difference exceeds tolerance → test fails
3. After shader modification: `cargo test --test render` → if expected change → `UPDATE_GOLDEN=1 cargo test` to update reference
4. Golden images managed via git LFS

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
    clients[0].set_latency(100ms);
    clients[0].move_forward();
    let predicted = clients[0].local_position();
    server.tick_n(10);
    let authoritative = server.player_position(0);
    assert_approx_eq!(predicted, authoritative, epsilon: 0.5);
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
```

### 7. Script sandbox safety tests

```rust
#[test]
fn sandbox_blocks_os_module() {
    let vm = create_sandboxed_vm();
    let result = vm.exec("import os; os.system('rm -rf /')");
    assert!(result.is_err());
}

#[test]
fn sandbox_blocks_network() {
    let vm = create_sandboxed_vm();
    let result = vm.exec("import socket");
    assert!(result.is_err());
}

#[test]
fn instruction_quota_enforced() {
    let vm = create_sandboxed_vm();
    let result = vm.exec("while True: pass");
    assert!(matches!(result, Err(QuotaExceeded { .. })));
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

Continuously track critical path performance to prevent regressions:

```
benches/
├── bench_chunk_ops.rs          # ChunkData get/set, S64 build, uniform check
├── bench_s64_build.rs          # flat → S64 conversion (uniform / sparse / dense chunks)
├── bench_ray_march.rs          # headless single-frame ray march timing
├── bench_simulation.rs         # thermal/fluid/granular single tick (1000 active chunks)
├── bench_serialize.rs          # bitcode + zstd/lz4 serialization throughput
└── bench_noise.rs              # fastnoise-lite terrain generation (single chunk / batch)
```

CI saves criterion output as artifacts → trend tracking → regression >10% flagged as warning.

## Per-phase verification matrix

| Phase | Milestone verification | Automated test coverage |
|-------|----------------------|------------------------|
| 0 | `cargo check --workspace` | Coordinate conversion proptest, material/reaction table loading, direction enum |
| 1 | Screen displays voxel block with PBR lighting (HDR pipeline) | S64 proptest, `shade_basic` golden image (Cook-Torrance), shader compilation check, HDR buffer format verification |
| 2 | Walk on spherical planet + spawn point + terrain | Planet generation determinism, chunk cache hit rate, `atmosphere_noon` golden |
| 3 | Water flows, sand falls, fire burns, wind blows | Energy/volume/mass conservation tests (including radiation + convection), deterministic replay, phase change proptest, wind field gradient direction correctness |
| 4 | Ship flies, collides, fractures, orbits | Momentum conservation, inertia tensor symmetry, BFS vs UnionFind connectivity, Kepler orbit propagation accuracy, SOI switching correctness |
| 5 | Full ray-traced image (PBR+HDR+SSS+clouds+bloom) | All golden image tests (20+ scenes), ray march benchmark, LUT precomputation correctness, tone mapping range verification |
| 6 | Through-wall muffling + underwater low-frequency | Acoustic DDA consistency with render DDA |
| 7 | Python controls robot | Sandbox safety tests, quota tests, API round-trip |
| 8 | Multiplayer: players see each other | In-process client-server integration tests, protocol round-trip proptest |
| 9 | `kill -9` recovery | Crash recovery test, event log replay consistency |
| 10 | Brush / blueprint / symmetry | Blueprint serialization round-trip, brush coverage correctness |
| 11 | Actor DAG parallel + no collision clipping | Scheduling determinism, load balancing metric assertions |
| 12 | glTF import and walkthrough | Voxelization parity correctness, known model voxel count assertions |
| 12b | Creature spawns, perceives, pathfinds, attacks | Behavior tree evaluation correctness, S64 sight ray cast consistency, pathfinding connectivity, body part damage degradation, spawn condition filtering |
| 12c | Tree generated via L-system, grows through stages | L-system determinism proptest, vegetation placement Poisson disk spacing, growth stage transitions, fire spread through canopy |
| 13 | Plant → grow → harvest full cycle | Crop growth deterministic replay, soil moisture conservation, irrigation fluid coupling correctness, greenhouse condition satisfaction |
| 14 | Signal → gate → machine → conveyor → output | Signal BFS proptest, recipe round-trip, power network Union-Find consistency, logistics item conservation |

## CI pipeline

```yaml
# Conceptual CI flow (GitHub Actions)
stages:
  - cargo check --workspace               # compilation check
  - cargo clippy -- -D warnings            # lint, zero warnings
  - cargo test --workspace                 # unit + proptest + integration
  - cargo test --test render               # golden image regression (requires lavapipe)
  - cargo bench --no-run                   # bench compilation check
  - cargo bench (nightly scheduled)        # full performance benchmarks (periodic)
```

CI environment:

- Headless GPU via `lavapipe` (Vulkan software renderer) or `swiftshader`
- Optional: multi-backend matrix testing (Vulkan + Metal + DX12)
- Golden image tolerance slightly relaxed for software renderers
