# 04. Simulation, Physics, and Actors

The simulation crate (`cosmos-simulate`) is structured around explicit subsystem passes. Each subsystem operates on its own set of active chunks, can be independently scheduled, and obeys the conservation laws stated in spec 10. Every formula in this document uses the SI units defined in spec 03.

## Determinism guarantee

Determinism is an iron law (spec 10). Every probabilistic decision in this crate uses a seeded RNG derived from a stable key, never a global thread-local generator:

```
fn chunk_rng(coord: ChunkCoord, tick: u64, salt: &'static str) -> Pcg64 {
    Pcg64::seeded_from(planet.seed, coord, tick, hash(salt))
}
```

Salt strings are fixed at compile time and live in a single `core::sim::salts` module — `"convection"`, `"granular_slide"`, `"combustion_spread"`, etc. Two replays of the same input from the same world snapshot must produce bitwise-identical world hashes at every checkpoint tick. Any subsystem that needs randomness without a stable key is rejected at design review.

## Active chunk tracking

`simulate/src/active.rs` maintains a per-subsystem active set inside an `EnumMap`-backed registry — there is no hardcoded field-per-subsystem struct, so adding a new simulation kind is a one-line enum extension and a registry insert:

```
#[derive(EnumIter, EnumCount, Eq, PartialEq, Hash, Copy, Clone)]
enum SimKind {
    Thermal,
    Fluid,
    Granular,
    Combustion,
    Chemistry,
    Signal,
    Agriculture,
    Vegetation,     // sapling growth ticks (spec 04b)
    Fauna,          // creature AI ticks (spec 04b)
    Logistics,
    Weather,
}

struct ActiveChunks {
    sets: EnumMap<SimKind, FxHashSet<ChunkCoord>>,
}
```

Activation rules:

- Voxel modification registers the chunk into the relevant subsystem sets based on the changed material's behavioural tags.
- A chunk that runs N consecutive ticks without state change in a subsystem is removed from that subsystem's active set.
- Adjacent-chunk activation also activates boundary neighbours (cross-chunk simulation requires neighbour reads).

This avoids simulating the entire world every tick — only chunks with active phenomena are processed.

## Thermal system

Three heat-transfer mechanisms are simulated. All run in a double-buffered pass: read from `temperature`, write to `temperature_next`, swap at tick end. Cross-chunk boundaries read neighbour chunks only (no write conflict).

### SoA thermal property cache

The inner conduction loop needs `thermal_conductivity`, `specific_heat`, `density`, and `emissivity` for every voxel, but the chunk stores only `MaterialId`. Per-voxel indirect lookup breaks SIMD contiguous-read patterns. When a chunk enters the thermal active set, a pre-expanded `[ThermalProps; CHUNK_VOLUME]` cache is built from the material registry and stored alongside the chunk's extension data. The conduction kernel reads from this contiguous array — SIMD-friendly, no indirection. The cache is invalidated and rebuilt only when voxels in the chunk change material.

### Conduction (Fourier law)

For each voxel pair across a face of area 1 m²:

```
q  = k_eff · (T_neighbour - T_self)         // heat flux density, W/m²
ΔT = q · dt / (ρ · c_p · L)                  // L = 1 m voxel edge
k_eff = 2 · k_self · k_neighbour / (k_self + k_neighbour)   // harmonic mean across the interface
```

Stability: `dt` is clamped per material so the discrete update never overshoots equilibrium (`dt ≤ 0.5 · ρ · c_p · L² / k_max`). The thermal pass therefore subdivides the 50 ms tick into substeps when high-conductivity materials demand it.

### Convection (fluid voxels)

A vertically adjacent fluid pair, same fluid type, lower voxel hotter than the upper by more than a temperature-threshold equivalent to the buoyancy crossing point: swap with probability proportional to `ΔT / (ρ · g · L / c_p)`. Probability is sampled with `chunk_rng(coord, tick, "convection")` so the result is reproducible.

### Radiation (Stefan-Boltzmann)

Voxels facing vacuum or transparent gas radiate energy:

```
q_rad = ε · σ · (T⁴ - T_env⁴)               // W/m², σ = 5.670 374 × 10⁻⁸
ΔT    = -q_rad · dt / (ρ · c_p · L)
```

This ensures lava and furnaces dissipate heat correctly even without conduction paths. Surrounding gas absorbs `q_rad · α_band` per spectral band derived from the material's `absorption` property — the same data the renderer uses for volumetric absorption.

## Phase change

Executed after the thermal pass:

- `T > boiling_point(P_local)` → liquid → gas, consuming `latent_heat_vaporisation` (J/kg)
- `T > melting_point` → solid → liquid, consuming `latent_heat_fusion`
- `T < melting_point` → liquid → solid, releasing `latent_heat_fusion`

Boiling point is pressure-dependent via Clausius-Clapeyron:

```
ln(P / P0) = -ΔH_vap / R · (1/T_boil - 1/T_boil_ref)
```

The Clausius-Clapeyron integral is precomputed per material into a small lookup table sampled at runtime. Phase change modifies `fluid_type` and `fluid_level` but does not change `MaterialId` — solid material identity is preserved through transitions. Energy is conserved across transitions to within 1e-6 (verified by spec 10's conservation tests).

## Unified fluid system

A single fluid simulation handles water, lava, acid, oil, and any future fluid type:

```
transfer_rate = (1.0 / viscosity).min(1.0)
```

Priority order: downward flow (gravity) → horizontal equalisation → density sorting (lighter fluids float).

**Pressure equalisation sub-step**: after level-based flow, BFS flood-fill connects same-type same-height fluid bodies → computes average level → redistributes. This eliminates "staircase water surface" artefacts. Runs every 4 ticks to amortise cost.

**Real-gas pressure**: gas voxels (fluid_type with `phase_at_293k = Gas`) compute pressure via the ideal gas law `P = n · R · T / V` where `n` is derived from `fluid_level` and the gas's `molar_mass`. This couples thermal expansion directly to pressure — heating a sealed room raises pressure, cooling it lowers pressure, and the `pressure` voxel field is the same value the renderer reads for atmospheric scattering.

**Upgrade path note**: the current cellular automata model is sufficient for large-scale fluid. A future upgrade can apply GPU Lattice Boltzmann Method (LBM) to a subset of camera-nearby "detail water" chunks for wave and splash effects. The data layout already supports a tile being marked `LbmTile` and switched to a finer-grained solver without disturbing surrounding cellular tiles.

## Granular material

Simulates sand, gravel, and other particulate materials.

### Parallelism vs bottom-up traversal

A bottom-to-top sweep prevents double-movement within a single tick, but it conflicts with rayon parallelisation. The granular pass therefore uses a **two-stage scheme** per tick:

1. **Stage A (parallel)**: each chunk independently produces a list of proposed moves (source → destination). Moves crossing chunk boundaries are recorded with the destination chunk.
2. **Stage B (sequential merge)**: a single thread walks the propose-buffer in spatial order, applying compatible moves and rejecting conflicts. The order is bottom-to-top, then by Morton code, so the result is identical regardless of how Stage A was scheduled.

Diagonal slides use `chunk_rng(coord, tick, "granular_slide")` so the same world snapshot tick replays identically.

## Combustion

Conditions: `T > ignition_point` and adjacent oxygen present (oxygen is tracked in the gas voxel's `fluid_type = MaterialId(O₂)` and `fluid_level`).

Effects: releases `combustion_enthalpy_per_voxel_j` of heat → consumes the burning material → reduces neighbour oxygen level by stoichiometric amount → produces ash (`MaterialId(ash)`) and CO₂ (`MaterialId(co₂)`) in proportions defined by the reaction registry. Heat propagates via conduction → may ignite neighbours, enabling fire spread.

`ash` and `co₂` are first-class entries in `materials.toml` with realistic properties: ash is granular, low density, no flammability; CO₂ is a gas with its own absorption spectrum that affects atmospheric rendering inside enclosed burning rooms.

## Chemistry

Traverses all active chunks, checks adjacent voxel pairs against the reaction registry (brute-force matching — the reaction table is only tens of entries). Matching pairs apply the product transformation and inject `enthalpy_per_voxel_j` into both voxels' temperature according to their heat capacities.

## Wind and weather

`simulate/src/weather.rs`:

- **Wind field**: per-chunk 3D wind vector (sparse `FxHashMap` — wind is macroscopic, not per-voxel).
- **Thermally driven**: inter-chunk temperature gradients drive wind direction. `wind_delta = -gradient(T_field) · convection_constant`.
- **Update frequency**: every 20 ticks (1 s at 20 Hz), not every tick.
- **Planetary base wind**: `PlanetDef` defines planet-level wind patterns (trade winds, polar circulation) derived from `axial_tilt` and `rotation_period`; thermal effects add local perturbation.
- **Precipitation**: clouds (rendered volumetrically in spec 05) carry an integrated water column. When the column exceeds saturation for a chunk and the cloud-base temperature is above freezing, the weather subsystem injects water-fluid voxels into the top cell of the column (rain). Below freezing it injects snow material. Hail forms when convective updraft exceeds a threshold. The particle system in spec 05 reads the same precipitation events to spawn rain/snow particles — there is one source of truth.
- **Gameplay coupling**:
  - Particle trajectories drift with wind.
  - Water surface: wind speed modulates Gerstner wave amplitude in `water.wgsl`.
  - Fire spread: wind direction biases combustion propagation.
  - Cloud movement: wind offsets weather map UV in `clouds.wgsl`.
  - Sound: wind noise volume scales with wind speed.

## Simulation scheduling

The active strategy emphasises **single-machine throughput**:

- **Spatial grouping**: checkerboard partitioning ensures chunks in the same group have no direct boundary write conflicts.
- **Rayon-driven parallel work**: `par_iter` over safe chunk groups within each subsystem.
- **Fine-grained progression**: a chunk that finishes thermal can immediately enter phase change / fluid, without waiting for a global barrier across all chunks.
- **Locality-aware scheduling**: chunks stored in contiguous memory, processed in spatial order for cache efficiency.
- **Deterministic order**: chunk visit order within each parallel group is pre-sorted by Morton code, not by hash-iteration order, so floating-point summation order is reproducible.

## Physics systems

The physics crate (`cosmos-physics`) handles rigid body dynamics for voxel-constructed objects.

### VoxelBody

```
VoxelBody {
    id: u64,
    chunks: FxHashMap<ChunkCoord, ChunkData>,
    position: DVec3,            // f64 world position (m)
    rotation: DQuat,
    velocity: DVec3,            // m/s
    angular_velocity: DVec3,    // rad/s
    // cached, recomputed on voxel change
    mass_kg: f64,
    center_of_mass: DVec3,
    inertia_tensor: DMat3,      // kg·m²
}
```

### Mass property computation

```
mass = Σ density_i · 1 m³                                // kg
center_of_mass = Σ (pos_i · mass_i) / total_mass          // m
inertia_tensor = Σ m_i · (|r_i|² · I₃ - r_i ⊗ r_i)         // kg·m²
```

Computed via `rayon::par_iter` over all chunks. Results are cached and recomputed only when voxels change (dirty flag).

### Rigid body integration

60 Hz fixed timestep, semi-implicit Euler:

- Gravity: `F = -G · M_planet · m_body / r² · r̂` (G = 6.674 30 × 10⁻¹¹ N·m²/kg², iterates over all planets within SOI).
- Linear: `v += (F/m) · dt`, `pos += v · dt`.
- Rotational: `ω += I⁻¹ · τ · dt`, `q += 0.5 · ω_quat · q · dt`, normalise.

Multiple VoxelBody integrations are independent → `rayon::par_iter` parallelism. Collision broadphase is also parallelised; narrowphase executes sequentially per interaction pair to keep results deterministic.

### Collision detection

- VoxelBody vs world: surface voxels of the body are world-transformed → query against world voxels.
- VoxelBody vs VoxelBody: AABB broadphase → voxel-level narrowphase.
- Collision response: penetration normal + impulse separation conserving momentum and angular momentum.

### Structural connectivity and fracture

When voxels are destroyed:

1. `petgraph::UnionFind` checks connectivity of the remaining structure.
2. Disconnected components → split into new `VoxelBody` instances.
3. New bodies inherit velocity + angular velocity contribution from the parent.
4. Large structure flood fill runs asynchronously via `tokio::spawn_blocking`.

### Buoyancy and fluid drag

```
buoyancy = Σ ρ_fluid · g · V_voxel · UP                  // per submerged voxel
drag     = -0.5 · ρ_medium · C_d · A · v · |v|            // ρ_medium pulled from local fluid_type / pressure
```

### Orbital mechanics

`physics/src/orbit.rs`:

```
KeplerOrbit {
    semi_major_axis_m: f64,
    eccentricity: f64,
    inclination_rad: f64,
    longitude_ascending: f64,
    argument_periapsis: f64,
    mean_anomaly_epoch: f64,
}
```

**On-rails vs active physics**: VoxelBodies far from planet surfaces with engines off switch to Kepler analytic propagation (zero cost). Engine activation or surface proximity switches back to N-body integration.

- Switch condition: `distance_to_nearest_surface > threshold_m AND |Δv| < epsilon for N ticks`.

**Sphere of influence (SOI)**: each planet has an SOI radius derived from `r_soi = a · (m_planet / M_star)^(2/5)` (patched-conics approximation). Entering/leaving SOI switches the gravitational reference body without abrupt trajectory snap — the patch is applied at the SOI boundary.

**Hohmann transfer helper**: given current and target orbits, computes two-impulse burns. Exposed to scripting through the orbit capability (see spec 08).

## Actor model

Chunk actors remain part of the architecture, but the active interpretation is local rather than distributed.

### ChunkActor

```
ChunkActor {
    coord: ChunkCoord,
    data: ChunkData,
    active_systems: SimKindMask,    // bitmask over SimKind variants
    mailbox: flume channel,         // explicitly process-local, not networked
}
```

### Message system

```
ChunkMessage {
    FluidFlow,
    HeatTransfer,
    QueryVoxel(oneshot),
}
```

Messages are process-internal scheduling signals only. High-frequency neighbour reads use shared-memory direct access; messages are for scheduling, invalidation, async queries, and low-frequency control flow.

### Local scheduler

- `petgraph` DAG topological sort + rayon parallel dispatch of dependency-free tasks.
- **Adaptive tick rate**: high-activity regions prioritised, low-activity regions reduced to every 2-4 ticks.
- **Budget control**: per-tick CPU time budget, overflow defers low-priority chunks.
- **Checkerboard parallel**: spatial even/odd grouping ensures no direct boundary write conflicts within a group.
- **Fine-grained pipeline**: individual chunks progress through thermal → phase change → fluid immediately after completion, without global barriers.

## Memory locality and NUMA

The project prioritises memory locality because modern servers provide a high vertical-scaling ceiling:

- **Contiguous memory pools**: chunk storage evolves from `FxHashMap<ChunkCoord, Box<ChunkData>>` toward `Vec/Slab + index table`, avoiding scattered small-object allocation.
- **Spatial ordering**: chunks in physical memory ordered by Hilbert or Morton curve as a memory-layout strategy.
- **NUMA awareness**: threads prefer to process chunks in their local NUMA node's contiguous range, reducing cross-node memory access.
- **Target platform assumption**: high-end single-machine servers reach 96-192 cores and 1-2 TB RAM and benefit fully; commodity machines (8-16 cores, 32 GB) get the same scheduler with reduced concurrent active-chunk counts. The minimum host profile that must remain playable is documented in spec 11.
